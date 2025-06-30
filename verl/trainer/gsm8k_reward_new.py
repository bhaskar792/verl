# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re

def extract_solution(solution_str, method="strict"):
    assert method in ["strict", "flexible"]

    if method == "strict":
        # this also tests the formatting of the model
        solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
        if solution is None:
            final_answer = None
        else:
            final_answer = solution.group(0)
            final_answer = final_answer.split("#### ")[1].replace(",", "").replace("$", "")
    elif method == "flexible":
        answer = re.findall("(\\-?[0-9\\.\\,]+)", solution_str)
        final_answer = None
        if len(answer) == 0:
            # no reward is there is no answer
            pass
        else:
            invalid_str = ["", "."]
            # find the last number that is not '.'
            for final_answer in reversed(answer):
                if final_answer not in invalid_str:
                    break
    return final_answer


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """The scoring function for GSM8k.

    Reference: Trung, Luong, et al. "Reft: Reasoning with reinforced fine-tuning." Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2024.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    # answer = extract_solution(solution_str=solution_str, method=method)
    # if answer is None:
    #     return 0
    # else:
    #     if answer == ground_truth:
    #         return score
    #     else:
    #         return format_score
    # WEIGHTS = [1,1,1,1,1] # [correctness, integer, strict_format, soft_format, xml_count]
    WEIGHTS = {
        "correctness": 1,
        "integer": 1,
        "strict_format": 1,
        "soft_format": 1,
        "xml_count": 1
    }

    correctness = correctness_reward_func(solution_str, ground_truth) * WEIGHTS["correctness"]
    integer = int_reward_func(solution_str) * WEIGHTS["integer"]
    strict_format = strict_format_reward_func(solution_str) * WEIGHTS["strict_format"]
    soft_format = soft_format_reward_func(solution_str) * WEIGHTS["soft_format"]
    xml_count = xmlcount_reward_func(solution_str) * WEIGHTS["xml_count"]
    print('------'*20)
    print(f"Correctness: {correctness}, Integer: {integer}, Strict Format: {strict_format}, Soft Format: {soft_format}, XML Count: {xml_count}")
    return float(correctness + integer + strict_format + soft_format + xml_count)

def extract_xml_answer(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()

def extract_hash_answer(text: str) -> str | None:
    if "####" not in text:
        return None
    return text.split("####")[1].strip().replace(",", "").replace("$", "")



def correctness_reward_func(completions, answer, **kwargs) -> list[float]:
    # completions and answer are both strings
    # print("-------"*20)
    # print(type(completions))
    # print('-------'*20)
    response = completions
    extracted_response = extract_xml_answer(response)
    print('-'*20, f"\nAnswer:\n{answer}", f"\nResponse:\n{response}", f"\nExtracted:\n{extracted_response}")
    return 2.0 if extracted_response == answer else 0.0

def int_reward_func(completions, **kwargs) -> list[float]:
    # responses = [completion[0]['content'] for completion in completions]
    extracted_response = extract_xml_answer(completions)
    return 0.5 if extracted_response.isdigit() else 0.0

def strict_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$"
    # responses = [completion[0]["content"] for completion in completions]
    # matches = [re.match(pattern, r, flags=re.DOTALL) for r in completions] 
    matches = re.match(pattern, completions, flags=re.DOTALL)
    return 0.5 if matches else 0.0 

def soft_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    # responses = [completion[0]["content"] for completion in completions]
    matches = re.match(pattern, completions, flags=re.DOTALL)
    return 0.5 if matches else 0.0 

def count_xml(text) -> float:
    count = 0.0
    if text.count("<reasoning>\n") == 1:
        count += 0.125
    if text.count("\n</reasoning>\n") == 1:
        count += 0.125
    if text.count("\n<answer>\n") == 1:
        count += 0.125
        count -= len(text.split("\n</answer>\n")[-1])*0.001
    if text.count("\n</answer>") == 1:
        count += 0.125
        count -= (len(text.split("\n</answer>")[-1]) - 1)*0.001
    return count

def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    # contents = [completion[0]["content"] for completion in completions]
    # contents = [completions]
    # return [count_xml(c) for c in contents]
    return count_xml(completions)

# # Copyright 2024 Bytedance Ltd. and/or its affiliates
# #
# # Licensed under the Apache License, Version 2.0 (the "License");
# # you may not use this file except in compliance with the License.
# # You may obtain a copy of the License at
# #
# #     http://www.apache.org/licenses/LICENSE-2.0
# #
# # Unless required by applicable law or agreed to in writing, software
# # distributed under the License is distributed on an "AS IS" BASIS,
# # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # See the License for the specific language governing permissions and
# # limitations under the License.
# """
# Preprocess the GSM8k dataset to parquet format
# """

# import argparse
# import os
# import re

# import datasets

# from verl.utils.hdfs_io import copy, makedirs


# def extract_solution(solution_str):
#     solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
#     assert solution is not None
#     final_solution = solution.group(0)
#     final_solution = final_solution.split("#### ")[1].replace(",", "")
#     return final_solution


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--local_dir", default="~/data/gsm8k")
#     parser.add_argument("--hdfs_dir", default=None)

#     args = parser.parse_args()

#     data_source = "openai/gsm8k"

#     dataset = datasets.load_dataset(data_source, "main")

#     train_dataset = dataset["train"]
#     test_dataset = dataset["test"]

#     instruction_following = 'Let\'s think step by step and output the final answer after "####".'

#     # add a row to each data item that represents a unique id
#     def make_map_fn(split):
#         def process_fn(example, idx):
#             question_raw = example.pop("question")

#             question = question_raw + " " + instruction_following

#             answer_raw = example.pop("answer")
#             solution = extract_solution(answer_raw)
#             data = {
#                 "data_source": data_source,
#                 "prompt": [
#                     {
#                         "role": "user",
#                         "content": question,
#                     }
#                 ],
#                 "ability": "math",
#                 "reward_model": {"style": "rule", "ground_truth": solution},
#                 "extra_info": {
#                     "split": split,
#                     "index": idx,
#                     "answer": answer_raw,
#                     "question": question_raw,
#                 },
#             }
#             return data

#         return process_fn

#     train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
#     test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

#     local_dir = args.local_dir
#     hdfs_dir = args.hdfs_dir

#     train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
#     test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))

#     if hdfs_dir is not None:
#         makedirs(hdfs_dir)

#         copy(src=local_dir, dst=hdfs_dir)




# SYSTEM_PROMPT = """
# Respond in the following format:

# <reasoning>
# ...
# </reasoning>
# <answer>
# ...
# </answer>
# """

# XML_COT_FORMAT = """\
# <reasoning>
# {reasoning}
# </reasoning>
# <answer>
# {answer}
# </answer>
# """

# def extract_xml_answer(text: str) -> str:
#     answer = text.split("<answer>")[-1]
#     answer = answer.split("</answer>")[0]
#     return answer.strip()

# def extract_hash_answer(text: str) -> str | None:
#     if "####" not in text:
#         return None
#     return text.split("####")[1].strip().replace(",", "").replace("$", "")

# # uncomment middle messages for 1-shot prompting
# def get_gsm8k_questions(split = "train") -> Dataset:
#     data = load_dataset('openai/gsm8k', 'main')[split] # type: ignore
#     data = data.map(lambda x: { # type: ignore
#         'prompt': [
#             {'role': 'system', 'content': SYSTEM_PROMPT},
#             {'role': 'user', 'content': 'What is the largest single-digit prime number?'},
#             {'role': 'assistant', 'content': XML_COT_FORMAT.format(
#                reasoning="9 is divisble by 3 and 8 is divisible by 2, but 7 is prime.",
#                answer="7"
#             )},
#             {'role': 'user', 'content': x['question']}
#         ],
#         'answer': extract_hash_answer(x['answer'])
#     }) # type: ignore
#     return data # type: ignore

# dataset = get_gsm8k_questions()




### Verl in TRL format and prompt



import argparse
import os
import re
from datasets import load_dataset

SYSTEM_PROMPT = """
Respond in the following format:

<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""

XML_COT_FORMAT = """\
<reasoning>
{reasoning}
</reasoning>
<answer>
{answer}
</answer>
"""

def extract_hash_answer(text: str) -> str | None:
    if "####" not in text:
        return None
    return text.split("####")[1].strip().replace(",", "").replace("$", "")

def make_map_fn(split):
    def process_fn(example, idx):
        question_raw = example["question"]
        answer_raw = example["answer"]
        # 1-shot demonstration
        prompt = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': 'What is the largest single-digit prime number?'},
            {'role': 'assistant', 'content': XML_COT_FORMAT.format(
                reasoning="9 is divisible by 3 and 8 is divisible by 2, but 7 is prime.",
                answer="7"
            )},
            {'role': 'user', 'content': question_raw}
        ]
        solution = extract_hash_answer(answer_raw)
        data = {
            "data_source": "openai/gsm8k",
            "prompt": prompt,
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": solution},
            "extra_info": {
                "split": split,
                "index": idx,
                "answer": answer_raw,
                "question": question_raw,
            },
        }
        return data
    return process_fn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="~/data/gsm8k")
    parser.add_argument("--hdfs_dir", default=None)
    args = parser.parse_args()

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)

    dataset = load_dataset("openai/gsm8k", "main")
    train_dataset = dataset["train"].map(function=make_map_fn("train"), with_indices=True)
    test_dataset = dataset["test"].map(function=make_map_fn("test"), with_indices=True)

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))

    if args.hdfs_dir is not None:
        from verl.utils.hdfs_io import copy, makedirs
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)











# # converting Verls prompt to TRL's prompt format

# import argparse
# import os
# import re
# from datasets import load_dataset

# def extract_hash_answer(text: str) -> str:
#     if "####" not in text:
#         return ""
#     return text.split("####")[1].strip().replace(",", "").replace("$", "")

# INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'

# def process(example):
#     question = example["question"]
#     answer_raw = example["answer"]
#     prompt = question + " " + INSTRUCTION
#     answer = extract_hash_answer(answer_raw)
#     return {
#         "prompt": prompt,
#         "answer": answer,
#         "raw_answer": answer_raw,
#         "question": question,
#     }

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--local_dir", default="~/data/gsm8k_trl")
#     args = parser.parse_args()

#     local_dir = os.path.expanduser(args.local_dir)
#     os.makedirs(local_dir, exist_ok=True)

#     dataset = load_dataset("openai/gsm8k", "main")
#     train_dataset = dataset["train"].map(process)
#     test_dataset = dataset["test"].map(process)

#     train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
#     test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))
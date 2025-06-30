import os
import ray
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.reward import load_reward_manager
from verl.utils.resource_pool import ResourcePoolManager, Role
from transformers import AutoTokenizer

# Initialize Ray (required for verl's distributed training)
if not ray.is_initialized():
    ray.init()

# Create configuration dictionary programmatically
# This replaces all the command line arguments
config = {
    "data": {
        "train_files": os.path.expanduser("~/data/gsm8k/train.parquet"),
        "val_files": os.path.expanduser("~/data/gsm8k/test.parquet"),
        "train_batch_size": 256,
        "max_prompt_length": 512,
        "max_response_length": 256
    },
    "actor_rollout_ref": {
        "model": {
            "path": "meta-llama/Llama-3.2-1B-Instruct"  # Or your model path
        },
        "actor": {
            "optim": {"lr": 5e-6},
            "ppo_mini_batch_size": 4,
            "ppo_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 4
        },
        "rollout": {
            "log_prob_micro_batch_size_per_gpu": 1,
            "tensor_model_parallel_size": 1,
            "gpu_memory_utilization": 0.1
        },
        "ref": {
            "log_prob_micro_batch_size_per_gpu": 1
        }
    },
    "critic": {
        "model": {
            "path": "meta-llama/Llama-3.2-1B-Instruct"  # Or your model path
        },
        "optim": {"lr": 5e-6},
        "ppo_micro_batch_size_per_gpu": 1
    },
    "algorithm": {
        "kl_ctrl": {"kl_coef": 0.001}
    },
    "trainer": {
        "logger": ["console"],
        "project_name": "YOUR_PROJECT_NAME",
        "experiment_name": "YOUR_RUN_NAME",
        "n_gpus_per_node": 1,
        "nnodes": 1,
        "save_freq": 100,
        "test_freq": 1,
        "total_epochs": 1,
        "max_steps": 25
    }
}

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained(config["actor_rollout_ref"]["model"]["path"])

# Define roles and resource mapping
roles = [Role.ActorRollout, Role.Critic, Role.RefPolicy]
role_worker_mapping = {
    Role.ActorRollout: "ActorRolloutRefWorker",
    Role.Critic: "CriticWorker",
    Role.RefPolicy: "ActorRolloutRefWorker"
}

# Create resource pool
resource_pool_spec = {"global": {"num_gpus": config["trainer"]["n_gpus_per_node"]}}
mapping = {role: "global" for role in roles}
resource_pool_manager = ResourcePoolManager(resource_pool_spec, mapping)

# Create reward function
reward_fn = RewardManager(tokenizer)

# Initialize trainer
trainer = RayPPOTrainer(
    config=config,
    tokenizer=tokenizer,
    role_worker_mapping=role_worker_mapping,
    resource_pool_manager=resource_pool_manager,
    reward_fn=reward_fn
)

# Initialize workers and start training
trainer.init_workers()
trainer.fit()

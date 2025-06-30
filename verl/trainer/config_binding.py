# training_args = GRPOConfig(
#     output_dir=output_dir,
#     run_name=run_name,
#     learning_rate=5e-6, #actor_rollout_ref.actor.optim.lr
#     adam_beta1 = 0.9,  # default with fsdp worker at 0.9 non configurable
#     adam_beta2 = 0.99, # default with fsdp worker at 0.999
#     weight_decay = 0.1,  # optim.weight_decay (default 0.01)
#     warmup_ratio = 0.1, # default 
lr_scheduler_type='cosine', # actor_rollout_ref.actor.optim.lr_scheduler default / optim.lr_decay_style
logging_steps=1,  ## mayeb actor_rollout_ref.actor.optim.total_training_steps (-1, must be overridden by programs)
bf16=True, # model.model_dtype (default fp32)
per_device_train_batch_size=1, # data.train_batch_size (default 1024) or actor_rollout_ref.actor.ppo_min_batch_size (default 256)
gradient_accumulation_steps=4,#
# ppo_mini_batch_size//actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu set to 256/16 = 16
num_generations=4, #actor_rollout_ref.rollout.n default ?5
max_prompt_length=256, #data.max_prompt_length (default 512)
max_completion_length=3072, #data.max_response_length (default 512)
num_train_epochs=1, # trainer.total_epochs
save_steps=100,  #trainer.save_freq
max_grad_norm=0.1, #actor_rollout_ref.actor.grad_clip
log_on_each_node=False, # not used
use_vllm=True, # actor_rollout_ref.rollout.name (hf/vllm/sglang)
vllm_mode="colocate", # not there in Verl
vllm_tensor_parallel_size=1, #actor_rollout_ref.rollout.tensor_model_parallel_size
vllm_gpu_memory_utilization=0.1, #actor_rollout_ref.rollout.gpu_memory_utilization
max_steps=25, # actor_rollout_ref.actor.optim.total_training_steps
#     push_to_hub=False,
#     report_to='wandb'
# )

verl_trl_bindings = {
    "learning_rate": "actor_rollout_ref.actor.optim.lr",
    "weight_decay": "optim.weight_decay",
    "warmup_ratio": "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio",
    "lr_scheduler_type": "actor_rollout_ref.actor.optim.lr_scheduler",
    "logging_steps": "actor_rollout_ref.actor.optim.total_training_steps",  # Note: Default -1, must be overridden by programs
    "bf16": "model.model_dtype",  # Default is fp32
    "per_device_train_batch_size": [
        "data.train_batch_size",                # Default 1024
        "actor_rollout_ref.actor.ppo_min_batch_size"  # Default 256
    ],
    "gradient_accumulation_steps": None,  # No direct Verl mapping provided
    "num_generations": "actor_rollout_ref.rollout.n",  # Default ?5
    "max_prompt_length": "data.max_prompt_length",  # Default 512
    "max_completion_length": "data.max_response_length",  # Default 512
    "num_train_epochs": "trainer.total_epochs",
    "save_steps": "trainer.save_freq",
    "max_grad_norm": "actor_rollout_ref.actor.grad_clip",
    "log_on_each_node": None,  # Not used
    "use_vllm": "actor_rollout_ref.rollout.name",  # (hf/vllm/sglang)
    "vllm_mode": None,  # Not present in Verl
    "vllm_tensor_parallel_size": "actor_rollout_ref.rollout.tensor_model_parallel_size",
    "vllm_gpu_memory_utilization": "actor_rollout_ref.rollout.gpu_memory_utilization",
    "max_steps": "actor_rollout_ref.actor.optim.total_training_steps"
}


# gradient_accumulation_steps=4,# ppo_mini_batch_size//actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu

set -x
python3 -m verl.trainer.main_ppo \
 data.train_files=$HOME/data/gsm8k/train.parquet \
 data.val_files=$HOME/data/gsm8k/test.parquet \
 data.train_batch_size=4 \
 data.max_prompt_length=256 \
 data.max_response_length=3072 \
 data.return_full_prompt=True\
 data.filter_overlong_prompts=True \
 actor_rollout_ref.model.path=meta-llama/Llama-3.2-1B-Instruct \
 actor_rollout_ref.actor.optim.lr=5e-6 \
 actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
 actor_rollout_ref.rollout.dtype=bfloat16 \
 actor_rollout_ref.actor.ppo_mini_batch_size=1 \
 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.2 \
 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
 actor_rollout_ref.rollout.n=4 \
 actor_rollout_ref.actor.grad_clip=0.1 \
 actor_rollout_ref.rollout.name=vllm \
 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.actor.optim.total_training_steps=25 \
 algorithm.kl_ctrl.kl_coef=0.001 \
 custom_reward_function.path=/workspace/verlgit/verl/verl/trainer/gsm8k_reward_new.py \
 critic.ppo_micro_batch_size_per_gpu=4 \
 critic.model.path=meta-llama/Llama-3.2-1B-Instruct \
 trainer.logger=['console'] \
 trainer.val_before_train=False \
 trainer.default_hdfs_dir=null \
 trainer.n_gpus_per_node=1 \
 trainer.nnodes=1 \
 trainer.save_freq=100 \
 trainer.test_freq=10 \
 trainer.resume_mode=disable \
 trainer.logger=['console','wandb'] \
 trainer.experiment_name=verl_batch4 \
 trainer.del_local_ckpt_after_load=True \
 trainer.total_epochs=1 2>&1 | tee verl_demo_batch4.log

 #  critic.optim.lr=1e-5 \
#  critic.model.path=meta-llama/Llama-3.2-1B-Instruct \
#  critic.ppo_micro_batch_size_per_gpu=4 \
#  trainer.logger = wandb\
# actor_rollout_ref.actor.optim.lr_scheduler=cosine \
#  optim.weight_decay=0.1 \
#  actor_rollout_ref.actor.ppo_mini_batch_size=64 \


#  model.fsdp_config.model_dtype=bf16 \
# \
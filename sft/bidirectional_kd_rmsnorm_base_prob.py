import glob
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Optional, Tuple, Union
import math
import lightning as L
import torch
from lightning.fabric.strategies import FSDPStrategy, XLAStrategy
from torch.utils.data import DataLoader
from functools import partial
from datetime import datetime
# support running without installing as a package
wd = Path(__file__).parent.parent.resolve()
sys.path.append(str(wd))
# from apex.optimizers import FusedAdam #torch optimizer has a cuda backend, which is faster actually
from lit_gpt.diffmodel import TransEncoder, Block, Config
from lit_gpt.packed_dataset import CombinedDataset, PackedDataset
from lit_gpt.speed_monitor import SpeedMonitorFabric as Monitor
from lit_gpt.speed_monitor import estimate_flops, measure_flops
from lit_gpt.utils import chunked_cross_entropy, get_default_supported_precision, num_parameters, step_csv_logger, lazy_load
from pytorch_lightning.loggers import WandbLogger
from flash_attn.losses.cross_entropy import CrossEntropyLoss
from dolly_data import preprocess_dolly
from transformers import AutoTokenizer
from tqdm.auto import tqdm
import random
import argparse
from safetensors.torch import load_file, save_file
from self_distillation_bi_rmsnrom_probablilty import SelfDistillation  
import subprocess


def parse_args():
    parse = argparse.ArgumentParser()
    parse.add_argument('--model', type=int, help='model parameters')
    parse.add_argument('--bs', type=int, default=8, help='batch size')
    parse.add_argument('--epoch', type=int, default=20, help='training epoch')
    parse.add_argument('--cfg', type=float, default=0., help='cfg drop ratio')
    parse.add_argument('--lr', type=float, default=2e-4, help='learning rate')
    parse.add_argument(
        '--pretrain_path',
        type=str,
        default='/data3/DB/dllm/models/mdm_safetensors/mdm-472M-100e18.safetensors',
        help='pretrain ckpt path',
    )
    # Self-distillation parameters
    parse.add_argument('--kd_alpha', type=float, default=1.0, help='weight for KD loss')
    parse.add_argument('--kd_temperature', type=float, default=1.0, help='temperature for KD')
    parse.add_argument('--n_encoder_layers', type=int, default=0, help='number of encoder layers (unused)')
    parse.add_argument('--n_decoder_layers', type=int, default=0, help='number of decoder layers (unused)')
    parse.add_argument('--wandb_project', type=str, default='Diffusion-Language-Model-Self-Distillation', help='wandb project name')
    parse.add_argument('--wandb_api_key', type=str, default=None, help='wandb API key for authentication')
    # Data parameters
    parse.add_argument('--data_path', type=str, default='/data3/dlm/PycharmProject/SMDM/data/dolly/raw.jsonl', help='path to training data file')
    
    # Difficulty-aware weighting parameters
    parse.add_argument('--weight_both_wrong', type=float, default=1.0, help='weight for tokens where both models are wrong (hard samples)')
    parse.add_argument('--weight_both_right', type=float, default=1.0, help='weight for tokens where both models are right (easy samples)')
    parse.add_argument('--weight_one_right', type=float, default=1.0, help='weight for tokens where one model is right (medium samples)')
    
    # Evaluation parameters
    parse.add_argument('--eval', action='store_true', help='run evaluation after training')
    parse.add_argument('--eval_script', type=str, default='/data3/dlm/PycharmProject/SMDM/scripts/eval/eval_main.py', help='path to eval_main.py script')
    parse.add_argument('--eval_datasets', type=str, nargs='+', default=['dolly', 'self-inst', 'sinst', 'vicuna'], help='datasets to evaluate')
    parse.add_argument('--eval_steps_list', type=int, nargs='+', default=[1, 2, 4, 8, 16], help='steps list for evaluation')
    parse.add_argument('--eval_data_root', type=str, default='/data3/dlm/PycharmProject/SMDM/data', help='data root for evaluation')
    parse.add_argument('--eval_context_length', type=int, default=2048, help='context length for evaluation')
    parse.add_argument('--eval_max_new_tokens', type=int, default=512, help='max new tokens for evaluation')
    parse.add_argument('--eval_cfg_scale', type=float, default=2.0, help='cfg scale for evaluation')
    parse.add_argument('--eval_temperature', type=float, default=1.0, help='temperature for evaluation')
    parse.add_argument('--eval_num_choices', type=int, default=1, help='num choices for evaluation')
    parse.add_argument('--eval_num_gpus', type=int, default=1, help='num gpus for evaluation')
    parse.add_argument('--eval_gpu_ids', type=str, default='0', help='gpu ids for evaluation')
    parse.add_argument('--eval_batch_size', type=int, default=4, help='batch size for evaluation')
    
    args = parse.parse_args()
    return args

args = parse_args()
model_name = f'Diff_LLaMA_{args.model}M'  # config
out_dir = Path('workdir')

# Hyperparameters
num_of_devices = 6
global_batch_size = args.bs
learning_rate = args.lr
if args.model <= 50:
    micro_batch_size = 8
elif args.model <= 1000:
    micro_batch_size = 4
else:
    micro_batch_size = 4
# max_step will be calculated after dataset loading based on actual dataset size
max_step = None  # Placeholder, will be set in main()
warmup_steps = None  # Will be calculated as 5% of max_step after dataset loading
log_step_interval = 10
save_step_interval = 50  # Save every 50 steps (will save at 50, 100, 150, ...)

weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
min_lr = learning_rate / 10

batch_size = global_batch_size // num_of_devices
gradient_accumulation_steps = batch_size // micro_batch_size
assert gradient_accumulation_steps > 0
warmup_iters = None  # Will be calculated after warmup_steps is set



max_iters = None  # Placeholder, will be set in main()
lr_decay_iters = None  # Placeholder, will be set in main()
log_iter_interval = log_step_interval * gradient_accumulation_steps

DEBUG_MASK_LOGGING = True 

hparams = {k: v for k, v in locals().items() if isinstance(v, (int, float, str)) and not k.startswith("_")}
logger = step_csv_logger("out", model_name, flush_logs_every_n_steps=log_iter_interval)


def forward_process(batch, total_dim=32000, eps=1e-3):
    b, l = batch.shape
    t = torch.rand((b,), device=batch.device)

    p_mask = (1 - eps) * t + eps
    p_mask = p_mask[:, None].repeat(1, l)

    mask_indices = torch.rand((b, l), device=batch.device) < p_mask
    noisy_batch = torch.where(mask_indices, total_dim, batch)
    return noisy_batch, p_mask


def extract_number(filename):
    match = re.search(r'iter-(\d+)-ckpt\.pth', str(filename))
    return int(match.group(1)) if match else 0


def run_evaluation(fabric, student_model_path, output_base_dir):
    """
    Run evaluation on the trained student model.
    This function is called after training if --eval flag is set.
    """
    if fabric.global_rank != 0:
        return 
    
    fabric.print("\n" + "="*80)
    fabric.print("Starting Evaluation...")
    fabric.print("="*80)
    
    model_path = str(Path(student_model_path).resolve())
    model_id = str(args.model)
    model_type = "mdm"
    
    log_dir = (output_base_dir / "eval_logs").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    
    for steps in args.eval_steps_list:
        fabric.print(f"\nRunning evaluation with STEPS={steps}...")
        eval_output_dir = (output_base_dir / f"eval_steps{steps}").resolve()
        eval_output_dir.mkdir(parents=True, exist_ok=True)
        
        for dataset in args.eval_datasets:
            log_file = log_dir / f"eval_steps{steps}_{dataset}.log"
            fabric.print(f"  Evaluating on {dataset}...")
            
            cmd = [
                "python", args.eval_script,
                "--model-path", model_path,
                "--model-id", model_id,
                "--model-type", model_type,
                "--dataset", dataset,
                "--data-root", args.eval_data_root,
                "--output-dir", str(eval_output_dir),
                "--steps", str(steps),
                "--cfg-scale", str(args.eval_cfg_scale),
                "--context-length", str(args.eval_context_length),
                "--max-new-tokens", str(args.eval_max_new_tokens),
                "--temperature", str(args.eval_temperature),
                "--num-choices", str(args.eval_num_choices),
                "--num-gpus", str(args.eval_num_gpus),
                "--gpu-ids", args.eval_gpu_ids,
                "--batch-size", str(args.eval_batch_size),
            ]
            
            try:
                with open(log_file, 'w') as f:
                    result = subprocess.run(
                        cmd,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        text=True,
                        cwd='/data3/dlm/PycharmProject/SMDM'
                    )
                if result.returncode == 0:
                    fabric.print(f"    ✓ {dataset} evaluation completed. Log: {log_file}")
                else:
                    fabric.print(f"    ✗ {dataset} evaluation failed with return code {result.returncode}. Check log: {log_file}")
            except Exception as e:
                fabric.print(f"    ✗ {dataset} evaluation failed with exception: {e}")
    
    fabric.print("\n" + "="*80)
    fabric.print("Evaluation completed!")
    fabric.print("="*80 + "\n")


def save_student_model(fabric, distillation_module, save_path):
    """
    Save only the student model separately in safetensors format.
    This can be easily commented out if not needed.
    """
    try:
        # Get the underlying student model (unwrap from DDP if needed)
        if hasattr(distillation_module, 'module'):
            student_model = distillation_module.module.student_model
        else:
            student_model = distillation_module.student_model
        
        # Get state dict
        student_state_dict = student_model.state_dict()
        
        # Save as safetensors
        save_file(student_state_dict, save_path)
        fabric.print(f"Student model saved to {save_path}")
        return True
    except Exception as e:
        fabric.print(f"Failed to save student model: {e}")
        return False


def save_teacher_model(fabric, distillation_module, save_path):
    """
    Save teacher configuration (student_model + teacher_rmsnorm) in safetensors format.
    Teacher uses student_model backbone with separate teacher_rmsnorm.
    """
    try:
        # Get the underlying models (unwrap from DDP if needed)
        if hasattr(distillation_module, 'module'):
            student_model = distillation_module.module.student_model
            teacher_rmsnorm = distillation_module.module.teacher_rmsnorm
        else:
            student_model = distillation_module.student_model
            teacher_rmsnorm = distillation_module.teacher_rmsnorm
        
        # Create teacher state dict: student_model + teacher_rmsnorm
        teacher_state_dict = {}
        
        # Add student model parameters (backbone)
        for name, param in student_model.state_dict().items():
            teacher_state_dict[f"model.{name}"] = param
        
        # Add teacher RMSNorm parameters (the key difference)
        for name, param in teacher_rmsnorm.state_dict().items():
            teacher_state_dict[f"teacher_rmsnorm.{name}"] = param
        
        # Save as safetensors
        save_file(teacher_state_dict, save_path)
        fabric.print(f"Teacher model (backbone + RMSNorm) saved to {save_path}")
        return True
    except Exception as e:
        fabric.print(f"Failed to save teacher model: {e}")
        return False


def setup(
    devices: int = 6,
    precision: Optional[str] = None,
    tpu: bool = False,
    resume: Union[bool, Path] = True,
) -> None:
    global out_dir
    # Add timestamp to create unique directory for each training run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Simplified: Pure DLM-to-DLM with random noise
    hp_name = f'mdm-pure-random-noise-dolly-{args.model}M-lr={args.lr}_cfg={args.cfg}'
    out_dir = Path('workdir/finetune_pure-random-noise-kd-with-RMSnorm_prob_based') / timestamp / hp_name
    pretrain_path = args.pretrain_path
    
    # Login to wandb if API key is provided
    if args.wandb_api_key:
        import wandb
        wandb.login(key=args.wandb_api_key)
    
    # Include timestamp in wandb run name for easy tracking
    wandb_run_name = f"{timestamp}_{hp_name}"
    wandb_logger = WandbLogger(name=wandb_run_name, save_dir=out_dir, project=args.wandb_project)

    # Use bf16-true for consistent dtype (rope_cache is built in bfloat16)
    precision = precision or "bf16-true"

    if devices > 1:
        if tpu:
            # For multi-host TPU training, the device count for Fabric is limited to the count on a single host.
            devices = "auto"
            strategy = XLAStrategy(sync_module_states=False)
        else:
            # Use DDP (no need for find_unused_parameters since all params are used)
            strategy = "ddp"
    else:
        strategy = "auto"

    fabric = L.Fabric(devices=devices, strategy=strategy, precision=precision, loggers=[logger, wandb_logger])
    fabric.print(hparams)
    
    # Print difficulty weights configuration
    fabric.print(f"\nDifficulty-aware weighting:")
    fabric.print(f"  - both_wrong: {args.weight_both_wrong}")
    fabric.print(f"  - both_right: {args.weight_both_right}")
    fabric.print(f"  - one_right: {args.weight_one_right}\n")
    
    #fabric.launch(main, train_data_dir, val_data_dir, resume)
    final_student_path = main(fabric, pretrain_path, resume)
    
    # Run evaluation if --eval flag is set
    if args.eval and final_student_path is not None:
        run_evaluation(fabric, final_student_path, out_dir)


def main(fabric, pretrain_path, resume):
    monitor = Monitor(fabric, window_size=2, time_unit="seconds", log_iter_interval=log_iter_interval)

    if fabric.global_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    config = Config.from_name(model_name)

    tokenizer = AutoTokenizer.from_pretrained('/data3/DB/dllm/tokenizers/tinyllama',
                                              padding_side="right", use_fast=True)

    fabric.print(f"Loading training data from {args.data_path}")
    train_set = preprocess_dolly(args.data_path, tokenizer)
    
    # Calculate max_step based on actual dataset size
    global max_step, max_iters, lr_decay_iters, warmup_steps, warmup_iters
    dataset_size = len(train_set)
    max_step = int(dataset_size * args.epoch / global_batch_size)
    # Set warmup_steps to 5% of max_step
    warmup_steps = int(max_step * 0.05)
    max_iters = max_step * gradient_accumulation_steps
    warmup_iters = warmup_steps * gradient_accumulation_steps
    lr_decay_iters = max_iters
    fabric.print(f"Dataset size: {dataset_size}, max_step: {max_step}, warmup_steps: {warmup_steps} (5% of max_step), max_iters: {max_iters}")

    fabric.seed_everything(3407)  # same seed for every process to init model (FSDP)
    train_dataloader = DataLoader(train_set, batch_size=micro_batch_size, shuffle=True, drop_last=True,
                                      num_workers=8, pin_memory=True, persistent_workers=True)
    train_dataloader = fabric.setup_dataloaders(train_dataloader)

    fabric.print(f"Loading model with {config.__dict__}")
    t0 = time.perf_counter()
    with fabric.init_module(empty_init=False):
        model = TransEncoder(config)
        model.apply(partial(model._init_weights ,n_layer=config.n_layer))

        ckpt_dic = load_file(pretrain_path)
        model.load_state_dict(ckpt_dic)
        fabric.print(f"Loading model from {pretrain_path}")

    fabric.print(f"Time to instantiate model: {time.perf_counter() - t0:.02f} seconds.")
    fabric.print(f"Base model parameters: {num_parameters(model):,}")

    # Initialize self-distillation module (pure DLM-to-DLM)
    fabric.print("Initializing pure DLM-to-DLM self-distillation with random noise...")
    distillation_module = SelfDistillation(
        student_model=model,
        config=config,
        n_encoder_layers=0,  # No encoder
        n_decoder_layers=0   # No decoder
    )

    # Only setup distillation_module (which includes the model)
    distillation_module = fabric.setup(distillation_module)
    
    # Log total parameters including RMSNorm
    total_params = num_parameters(distillation_module)
    base_params = num_parameters(model)
    added_params = total_params - base_params
    fabric.print(f"Total parameters (with RMSNorm): {total_params:,}")
    fabric.print(f"  - Base model: {base_params:,}")
    fabric.print(f"  - Added (RMSNorm): {added_params:,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        distillation_module.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(beta1, beta2), foreach=False
    )
    # optimizer = FusedAdam(distillation_module.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(beta1, beta2),adam_w_mode=True)
    optimizer = fabric.setup_optimizers(optimizer)

    state = {
        "distillation_module": distillation_module,
        "optimizer": optimizer, 
        "hparams": hparams, 
        "iter_num": 0, 
        "step_count": 0
    }

    if resume is True:
        try:
            resume = sorted(out_dir.glob("*.pth"), key=extract_number)[-1]
        except:
            resume = False
    if resume :
        fabric.print(f"Resuming training from {resume}")
        fabric.load(resume, state)

    train_time = time.perf_counter()
    final_student_path = train(fabric, state, train_dataloader, monitor, resume, tokenizer)
    fabric.print(f"Training time: {(time.perf_counter()-train_time):.2f}s")
    if fabric.device.type == "cuda":
        fabric.print(f"Memory used: {torch.cuda.max_memory_allocated() / 1e9:.02f} GB")
    
    return final_student_path


def train(fabric, state, train_dataloader, monitor, resume, tokenizer):
    distillation_module = state["distillation_module"]
    model = distillation_module.student_model
    optimizer = state["optimizer"]
    final_student_path = None  # Track the last saved student model path
    
    # Build difficulty weights dict from args
    difficulty_weights = {
        'both_wrong': args.weight_both_wrong,
        'both_right': args.weight_both_right,
        'one_right': args.weight_one_right
    }

    with torch.device("meta"):
        meta_model = TransEncoder(model.config)
        # "estimated" is not as precise as "measured". Estimated is optimistic but widely used in the wild.
        # When comparing MFU or FLOP numbers with other projects that use estimated FLOPs,
        # consider passing `SpeedMonitor(flops_per_batch=estimated_flops)` instead
        estimated_flops = estimate_flops(meta_model) * micro_batch_size
        fabric.print(f"Estimated TFLOPs: {estimated_flops * fabric.world_size / 1e12:.2f}")
        x = torch.randint(0, 1, (micro_batch_size, model.config.block_size))
        # measured_flos run in meta. Will trigger fusedRMSNorm error
        #measured_flops = measure_flops(meta_model, x)
        #fabric.print(f"Measured TFLOPs: {measured_flops * fabric.world_size / 1e12:.2f}")
        del meta_model, x

    total_lengths = 0
    total_t0 = time.perf_counter()

    if fabric.device.type == "xla":
        import torch_xla.core.xla_model as xm

        xm.mark_step()
    
    
    initial_iter = state["iter_num"]
    curr_iter = 0
    progress_bar = None
    if fabric.global_rank == 0:
        progress_bar = tqdm(
            total=max_step,  # Total steps (optimizer updates), not iterations
            initial=state["step_count"],  # Start from current step count
            desc="Finetuning",
            dynamic_ncols=True,
        )

    def get_train_dataloader(dataset_loader):
        while True:
            for data in dataset_loader:
                yield data
    train_dataloader_ = get_train_dataloader(train_dataloader)
            
    loss_func = CrossEntropyLoss(reduction='none')
    
    # Test saving student and teacher models at step 0 (can be commented out later)
    if state["step_count"] == 0 and fabric.global_rank == 0:
        test_student_path = out_dir / "student-step-000000-test.safetensors"
        test_teacher_path = out_dir / "teacher-step-000000-test.safetensors"
        fabric.print("Testing student and teacher model save at step 0...")
        save_student_model(fabric, distillation_module, test_student_path)
        save_teacher_model(fabric, distillation_module, test_teacher_path)
    
    try:
        for train_data in train_dataloader_:
            # resume loader state. This is not elegant but it works. Should rewrite it in the future.
            if resume:
                if curr_iter < initial_iter:
                    curr_iter += 1
                    continue
                else:
                    resume = False
                    curr_iter = -1
                    fabric.barrier()
                    fabric.print("resume finished, taken {} seconds".format(time.perf_counter() - total_t0))
            if state["iter_num"] >= max_iters:
                break
        
        # determine and set the learning rate for this iteration
            lr = get_lr(state["iter_num"]) if decay_lr else learning_rate
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            iter_t0 = time.perf_counter()
            input_ids = train_data['data'] # [prompt + answer + padding], length=2048
            prompt_length = train_data['input_length']  # prompt length
            length = train_data['length'] # [prompt + answer] length
            max_length = length.max().item()
            input_ids = input_ids[:, :max_length]

            total_dim = 32000
            device = input_ids.device
            
            # ===== Random Noise Level Approach =====
            # Student: Random noise (base)
            student_t = torch.rand(1, device=device).item()
            student_noisy_input, student_p_mask = forward_process(input_ids, total_dim=total_dim, eps=student_t)
            
            # Teacher: Lower noise (0 ~ student_t), derived from student
            teacher_t = torch.rand(1, device=device).item() * student_t
            teacher_noisy_input, teacher_p_mask = forward_process(input_ids, total_dim=total_dim, eps=teacher_t)
            
            # Keep prompt clean for both
            temp_tensor = torch.arange(student_noisy_input.size(1), device=device).expand(student_noisy_input.size(0), student_noisy_input.size(1))
            prompt_index = (temp_tensor < prompt_length.unsqueeze(1))
            student_noisy_input[prompt_index] = input_ids[prompt_index].clone()
            teacher_noisy_input[prompt_index] = input_ids[prompt_index].clone()
            
            student_mask_indices = (student_noisy_input == total_dim)
            teacher_mask_indices = (teacher_noisy_input == total_dim)
            
            # CFG drop
            if torch.rand(1, device=device) < args.cfg:
                student_noisy_input[prompt_index] = total_dim
                teacher_noisy_input[prompt_index] = total_dim

            # ===== Create mask for KD =====
            # Create position indices: which positions are valid (not padding)
            temp_tensor_for_valid = torch.arange(input_ids.size(1), device=device).unsqueeze(0).expand(input_ids.size(0), -1)
            valid_positions = temp_tensor_for_valid < length.unsqueeze(1)  # [B, L], True for valid (non-padding) positions
            
            # answer_mask for KD loss
            # Purpose: Compute KD loss ONLY on answer part (not prompt, not padding)
            # True = compute KD (answer), False = ignore (prompt or padding)
            # Compute KD on: NOT prompt AND valid
            answer_mask = (~prompt_index) & valid_positions  # [B, L], True for answer positions only

            # Debug logging
            if DEBUG_MASK_LOGGING and fabric.global_rank == 0 and state["iter_num"] < 3:
                sample_idx = 0
                prompt_len = prompt_length[sample_idx].item()
                total_len = length[sample_idx].item()
                answer_len = total_len - prompt_len
                student_mask_count = student_mask_indices[sample_idx].sum().item()
                teacher_mask_count = teacher_mask_indices[sample_idx].sum().item()
                fabric.print(
                    f"[DEBUG noise] iter {state['iter_num']} sample {sample_idx}: "
                    f"teacher_t={teacher_t:.3f}, student_t={student_t:.3f} | "
                    f"teacher_mask={teacher_mask_count}/{answer_len}, student_mask={student_mask_count}/{answer_len}"
                )

            is_accumulating = (state["iter_num"] + 1) % gradient_accumulation_steps != 0
            with fabric.no_backward_sync(distillation_module, enabled=is_accumulating):
                # Forward pass: pure DLM-to-DLM (different noise levels)
                logits, teacher_logits = distillation_module(
                    input_ids, 
                    student_noisy_input,
                    teacher_noisy_input,
                    return_teacher_logits=True
                )
                
                # Task loss (original DLM loss) for student
                if student_mask_indices.any():
                    student_token_count = student_mask_indices.sum().to(logits.dtype)
                    task_loss = loss_func(logits[student_mask_indices], input_ids[student_mask_indices]) / student_p_mask[student_mask_indices]
                    task_loss = task_loss.sum() / student_token_count
                else:
                    task_loss = logits.new_tensor(0.0)
                
                # Task loss for teacher
                if teacher_mask_indices.any():
                    teacher_token_count = teacher_mask_indices.sum().to(teacher_logits.dtype)
                    task_teacher_loss = loss_func(teacher_logits[teacher_mask_indices], input_ids[teacher_mask_indices]) / teacher_p_mask[teacher_mask_indices]
                    task_teacher_loss = task_teacher_loss.sum() / teacher_token_count
                else:
                    task_teacher_loss = teacher_logits.new_tensor(0.0)
                
                # Knowledge distillation loss with difficulty-aware weighting
                kd_loss = distillation_module.compute_kd_loss(
                    student_logits=logits,
                    teacher_logits=teacher_logits,
                    target_ids=input_ids,
                    target_mask=answer_mask,
                    temperature=args.kd_temperature,
                    alpha=args.kd_alpha,
                    difficulty_weights=difficulty_weights
                )
                
                # Combined loss
                loss = task_loss + task_teacher_loss + kd_loss
                
                fabric.backward(loss / gradient_accumulation_steps)

            if not is_accumulating:
                fabric.clip_gradients(distillation_module, optimizer, max_norm=grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                state["step_count"] += 1
                
                # Log to wandb every step (only when optimizer.step is called)
                fabric.log_dict({
                    "train/total_loss": loss.item(),
                    "train/task_loss": task_loss.item(),
                    "train/task_teacher_loss": task_teacher_loss.item(),
                    "train/kd_loss": kd_loss.item(),
                    "train/learning_rate": lr,
                }, state["step_count"])
                
            elif fabric.device.type == "xla":
                xm.mark_step()
            state["iter_num"] += 1
            # input_id: B L 
            total_lengths += input_ids.size(1)
            t1 = time.perf_counter()
            
            # Print every log_iter_interval
            if state["iter_num"] % log_iter_interval == 0:
                fabric.print(
                    f"iter {state['iter_num']} step {state['step_count']}: "
                    f"total_loss {loss.item():.4f}, task_loss {task_loss.item():.4f}, task_teacher_loss {task_teacher_loss.item():.4f}, kd_loss {kd_loss.item():.4f}, "
                    f"iter time: {(t1 - iter_t0) * 1000:.2f}ms{' (optimizer.step)' if not is_accumulating else ''}"
                    f" remaining time: {(t1 - total_t0) / (state['iter_num'] - initial_iter) * (max_iters - state['iter_num']) / 3600:.2f} hours. " 
                    # print days as well
                    f" or {(t1 - total_t0) / (state['iter_num'] - initial_iter) * (max_iters - state['iter_num']) / 3600 / 24:.2f} days. "
                )
 
            if progress_bar is not None and not is_accumulating:
                # Update progress bar only when optimizer step occurs
                progress_bar.update(1)
                progress_bar.set_postfix(
                    total_loss=f"{loss.item():.4f}",
                    task_loss=f"{task_loss.item():.4f}",
                    task_teacher_loss=f"{task_teacher_loss.item():.4f}",
                    kd_loss=f"{kd_loss.item():.4f}",
                    lr=f"{lr:.2e}",
                )

            monitor.on_train_batch_end(
                state["iter_num"] * micro_batch_size,
                t1 - total_t0,
                # this assumes that device FLOPs are the same and that all devices have the same batch size
                fabric.world_size,
                state["step_count"],
                flops_per_batch=estimated_flops,
                lengths=total_lengths,
                train_loss=loss.item(),
            )

            if not is_accumulating and (state["step_count"] % save_step_interval == 0 or state["step_count"] == max_step):
                checkpoint_path = out_dir / f"iter-{state['iter_num']:06d}-ckpt.pth"
                fabric.print(f"Saving checkpoint to {str(checkpoint_path)!r}")
                fabric.save(checkpoint_path, state)
                
                # Save student model separately
                student_path = out_dir / f"student-step-{state['step_count']:06d}.safetensors"
                if fabric.global_rank == 0:
                    save_student_model(fabric, distillation_module, student_path)
                final_student_path = student_path  # Update the final saved path
                
                # Save teacher model separately (with RMSNorm)
                teacher_path = out_dir / f"teacher-step-{state['step_count']:06d}.safetensors"
                if fabric.global_rank == 0:
                    save_teacher_model(fabric, distillation_module, teacher_path)
    finally:
        if progress_bar is not None:
            progress_bar.close()
    
    return final_student_path


# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)


if __name__ == "__main__":
    # Uncomment this line if you see an error: "Expected is_sm80 to be true, but got false"
    # torch.backends.cuda.enable_flash_sdp(False)
    torch.set_float32_matmul_precision("high")
    setup()
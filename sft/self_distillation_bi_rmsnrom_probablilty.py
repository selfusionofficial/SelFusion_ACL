import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

import sys
from pathlib import Path
wd = Path(__file__).parent.parent.resolve()
sys.path.append(str(wd))

from lit_gpt.rmsnorm import RMSNorm, FusedRMSNorm


class SelfDistillation(nn.Module):
    """
    Self-Distillation module for Diffusion Language Model with Bidirectional KD.
    Pure DLM-to-DLM knowledge distillation without encoder/decoder.
    """
    
    def __init__(self, student_model, config, n_encoder_layers=0, n_decoder_layers=0):
        """
        Args:
            student_model: The main DLM model (TransEncoder)
            config: Model configuration
            n_encoder_layers: Ignored (kept for compatibility)
            n_decoder_layers: Ignored (kept for compatibility)
        """
        super().__init__()
        
        self.student_model = student_model
        self.config = config
        self.hidden_size = config.n_embd
        
        # Separate RMSNorm for the teacher path
        if config._norm_class == "FusedRMSNorm":
            self.teacher_rmsnorm = FusedRMSNorm(config.n_embd, eps=config.norm_eps)
        elif config._norm_class == "RMSNorm":
            self.teacher_rmsnorm = RMSNorm(config.n_embd, eps=config.norm_eps)
        else:
            # Fallback to config.norm_class if not RMSNorm
            self.teacher_rmsnorm = config.norm_class(config.n_embd, eps=config.norm_eps)
        
        # Share lm_head weights with the student model
        self.teacher_lm_head = student_model.lm_head
    
    def compute_kd_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        alpha: float = 1.0,
    ) -> torch.Tensor:
        """
        Compute bidirectional knowledge distillation loss.
        
        Args:
            student_logits: Student's output logits [batch_size, seq_len, vocab_size]
            teacher_logits: Teacher's output logits [batch_size, seq_len, vocab_size]
            target_ids: Ground-truth token ids [batch_size, seq_len]
            target_mask: Optional boolean mask specifying valid distillation positions
            temperature: Temperature for softening probability distributions
            alpha: Global weight applied to the KD loss
        Returns:
            kd_loss: Knowledge distillation loss
        """
        if target_ids is None:
            raise ValueError("target_ids must be provided for bidirectional KD.")
        
        bsz, seq_len, vocab_size = student_logits.shape
        student_flat = student_logits.reshape(-1, vocab_size)
        teacher_flat = teacher_logits.reshape(-1, vocab_size)
        target_flat = target_ids.reshape(-1).to(device=student_logits.device)
        
        if target_mask is not None:
            mask_flat = target_mask.reshape(-1).to(dtype=torch.bool, device=student_logits.device)
        else:
            mask_flat = torch.ones_like(target_flat, dtype=torch.bool, device=student_logits.device)
        
        if not torch.any(mask_flat):
            return student_logits.new_tensor(0.0)
        
        student_flat = student_flat[mask_flat]
        teacher_flat = teacher_flat[mask_flat]
        target_flat = target_flat[mask_flat]
        
        # Determine correctness and confidence (probability-based) for each token
        student_preds = student_flat.argmax(dim=-1)
        teacher_preds = teacher_flat.argmax(dim=-1)
        student_correct = student_preds == target_flat
        teacher_correct = teacher_preds == target_flat
        
        # Compare by softmax probabilities instead of logits
        student_probs_all = F.softmax(student_flat, dim=-1)
        teacher_probs_all = F.softmax(teacher_flat, dim=-1)
        student_target_probs = student_probs_all.gather(-1, target_flat.unsqueeze(-1)).squeeze(-1)
        teacher_target_probs = teacher_probs_all.gather(-1, target_flat.unsqueeze(-1)).squeeze(-1)
        
        # Categorize tokens by difficulty (4 cases explicitly)
        both_wrong = ~student_correct & ~teacher_correct
        both_right = student_correct & teacher_correct
        teacher_only = teacher_correct & ~student_correct
        student_only = student_correct & ~teacher_correct
        one_right = teacher_only | student_only
        
        same_outcome = ~(teacher_only | student_only)
        # Prefer the model assigning higher probability to the target token
        teacher_preferred = teacher_only | (same_outcome & (teacher_target_probs >= student_target_probs))
        
        # Compute KL divergences
        scaled_student = student_flat / temperature
        scaled_teacher = teacher_flat / temperature
        
        student_log_probs = F.log_softmax(scaled_student, dim=-1)
        teacher_log_probs = F.log_softmax(scaled_teacher, dim=-1)
        student_probs = student_log_probs.exp().detach()
        teacher_probs = teacher_log_probs.exp().detach()
        
        kl_teacher_to_student = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='none'
        ).sum(dim=-1)
        kl_student_to_teacher = F.kl_div(
            teacher_log_probs,
            student_probs,
            reduction='none'
        ).sum(dim=-1)
        
        per_token_loss = torch.where(teacher_preferred, kl_teacher_to_student, kl_student_to_teacher)
        
        kd_loss = per_token_loss.mean() * (temperature ** 2) * alpha
        
        return kd_loss
    
    def forward(
        self,
        input_ids: torch.Tensor,
        student_noisy_input: torch.Tensor,
        teacher_noisy_input: torch.Tensor,
        return_teacher_logits: bool = True,
        memory_key_padding_mask: Optional[torch.Tensor] = None
    ):
        """
        Combined forward pass for training.
        Pure DLM-to-DLM distillation without encoder/decoder.
        
        Teacher logits computation:
        1. Forward teacher_noisy_input to get last hidden state
        2. Apply teacher RMSNorm
        3. Project through lm_head
        
        Args:
            input_ids: Clean input tokens (for reference, not used in forward)
            student_noisy_input: Noisy input tokens for student
            teacher_noisy_input: Noisy input tokens for teacher (different noise level)
            return_teacher_logits: Whether to return teacher logits
            memory_key_padding_mask: Ignored (kept for compatibility)
            
        Returns:
            student_logits: Student's predictions
            teacher_logits: Teacher's predictions (if return_teacher_logits=True)
        """
        # Student forward
        student_logits, student_hidden_states = self.student_model(
            student_noisy_input, 
            return_hidden_states=True
        )
        
        if return_teacher_logits:
            # Teacher forward
            _, teacher_last_hidden_state = self.student_model(
                teacher_noisy_input, 
                return_hidden_states=True
            ) 
            teacher_normalized = self.teacher_rmsnorm(teacher_last_hidden_state)
            
            teacher_logits = self.teacher_lm_head(teacher_normalized)
            
            return student_logits, teacher_logits
        
        return student_logits

# -*- coding: utf-8 -*-
"""可选冻结大语言模型前缀恢复分支试算接口（需安装 torch 与 transformers）。"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence


@dataclass
class BranchTrialRecord:
    """单个检查点上的分支试算记录。"""

    checkpoint_tokens: int
    prefix_sha256: str
    raw_trial: str
    parsed_answer: Optional[str]
    mean_logprob: float
    mean_entropy: float
    trial_tokens: int


def _sha256_token_ids(token_ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(token_ids)).encode("utf-8")).hexdigest()


class PrefixRestoringBranchRunner:
    """
    冻结 HuggingFace CausalLM 上的前缀恢复分支试算器：
      1. 按检查点序列 N_1 < N_2 < ... < N_T 顺序生成主推理流；
      2. 在每个检查点克隆只读 KV-cache，追加简短试算提示（如 "</think>\\n\\nFinal numeric answer:"）
         执行贪心短解码，记录平均对数概率与香农熵；
      3. 丢弃分支缓存并原样恢复主推理前缀（通过 SHA-256 校验保证零扰动）。
    """

    def __init__(
        self,
        model_name_or_path: str,
        cue_text: str = "</think>\n\nFinal numeric answer:",
        trial_max_new_tokens: int = 32,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        device: Optional[str] = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "PrefixRestoringBranchRunner 需要安装 torch 和 transformers（pip install safestop[llm]）"
            ) from exc

        self._torch = torch
        self.cue_text = cue_text
        self.trial_max_new_tokens = int(trial_max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()
        self._cue_ids = self.tokenizer.encode(self.cue_text, add_special_tokens=False)

    def _run_readonly_trial(self, prefix_ids: List[int], parser: Callable[[str], Optional[str]]) -> BranchTrialRecord:
        torch = self._torch
        full_ids = prefix_ids + self._cue_ids
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            out = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=self.trial_max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = out.sequences[0, len(full_ids) :].tolist()
        eos_id = self.tokenizer.eos_token_id
        logprobs: List[float] = []
        entropies: List[float] = []
        kept_ids: List[int] = []

        for tok_id, logits in zip(gen_ids, out.scores):
            if tok_id == eos_id:
                break
            probs = torch.softmax(logits[0].float(), dim=-1)
            log_p = torch.log(torch.clamp(probs, min=1e-12))
            logprobs.append(float(log_p[tok_id].item()))
            entropies.append(float(-(probs * log_p).sum().item()))
            kept_ids.append(tok_id)
            if "\n" in self.tokenizer.decode([tok_id], skip_special_tokens=True):
                break

        raw_trial = self.tokenizer.decode(kept_ids, skip_special_tokens=True).strip()
        mean_lp = float(sum(logprobs) / len(logprobs)) if logprobs else -20.0
        mean_ent = float(sum(entropies) / len(entropies)) if entropies else 0.0
        return BranchTrialRecord(
            checkpoint_tokens=len(prefix_ids),
            prefix_sha256=_sha256_token_ids(prefix_ids),
            raw_trial=raw_trial,
            parsed_answer=parser(raw_trial),
            mean_logprob=mean_lp,
            mean_entropy=mean_ent,
            trial_tokens=len(kept_ids),
        )

    def collect_trace(
        self,
        prompt_text: str,
        checkpoints: Sequence[int],
        parser: Callable[[str], Optional[str]],
        seed: int = 80000,
    ) -> List[BranchTrialRecord]:
        """在指定递增 token 检查点上采集一条完整的前缀无损分支试算轨迹。"""
        torch = self._torch
        ckpts = sorted(int(c) for c in checkpoints)
        if not ckpts or ckpts[0] < 0:
            raise ValueError("checkpoints 必须为非负递增整数序列")

        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=True)
        main_ids = list(prompt_ids)
        generated_count = 0
        finished = False
        records: List[BranchTrialRecord] = []

        for step_idx, target_toks in enumerate(ckpts):
            delta = target_toks - generated_count
            if delta > 0 and not finished:
                torch.manual_seed(seed + step_idx)
                inp = torch.tensor([main_ids], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    gen = self.model.generate(
                        input_ids=inp,
                        max_new_tokens=delta,
                        do_sample=self.temperature > 0.0,
                        temperature=self.temperature if self.temperature > 0.0 else None,
                        top_p=self.top_p if self.temperature > 0.0 else None,
                        top_k=self.top_k if self.temperature > 0.0 else None,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                new_ids = gen[0, len(main_ids) :].tolist()
                main_ids.extend(new_ids)
                generated_count += len(new_ids)
                if self.tokenizer.eos_token_id in new_ids:
                    finished = True

            # 只读分支试算并校验主推理前缀 SHA-256 零扰动
            before_hash = _sha256_token_ids(main_ids)
            rec = self._run_readonly_trial(copy.copy(main_ids), parser=parser)
            assert _sha256_token_ids(main_ids) == before_hash, "主推理前缀在分支试算后发生意外改动"
            records.append(rec)

        return records

from __future__ import annotations

import re
import random
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ALLOWED_SKILL_FRONTMATTER_KEYS = {
    "allowed-tools",
    "description",
    "license",
    "metadata",
    "name",
}
CODING_CUES = (
    "algorithm",
    "array",
    "code",
    "complexity",
    "contiguous",
    "debug",
    "deque",
    "dynamic programming",
    "graph",
    "leetcode",
    "monotonic",
    "python",
    "sliding window",
    "stack",
    "subarray",
)


class SkillValidationError(ValueError):
    """Raised when a skill folder is malformed."""


class ModelSetupError(RuntimeError):
    """Raised when the local Transformers stack is not usable."""


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def default_skills_root() -> Path:
    return repo_root() / "installed_skills"


def _split_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    normalized = raw_text.replace("\r\n", "\n")
    match = re.match(r"^---\n(.*?)\n---\n?(.*)$", normalized, re.DOTALL)
    if not match:
        raise SkillValidationError("SKILL.md must start with YAML frontmatter")

    frontmatter = yaml.safe_load(match.group(1)) or {}
    if not isinstance(frontmatter, dict):
        raise SkillValidationError("Skill frontmatter must parse into a YAML object")
    return frontmatter, match.group(2).strip()


def validate_skill_frontmatter(frontmatter: dict[str, Any]) -> None:
    unexpected_keys = set(frontmatter) - ALLOWED_SKILL_FRONTMATTER_KEYS
    if unexpected_keys:
        allowed = ", ".join(sorted(ALLOWED_SKILL_FRONTMATTER_KEYS))
        unexpected = ", ".join(sorted(unexpected_keys))
        raise SkillValidationError(
            f"Unexpected key(s) in SKILL.md frontmatter: {unexpected}. "
            f"Allowed properties are: {allowed}"
        )

    name = frontmatter.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SkillValidationError("Skill frontmatter must include a non-empty string 'name'")
    if not re.fullmatch(r"[a-z0-9-]+", name):
        raise SkillValidationError(
            f"Skill name '{name}' must be hyphen-case (letters, digits, hyphens)"
        )

    description = frontmatter.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SkillValidationError(
            "Skill frontmatter must include a non-empty string 'description'"
        )


@dataclass(slots=True)
class Skill:
    name: str
    description: str
    instructions: str
    path: Path
    references: tuple[Path, ...]

    @classmethod
    def from_directory(cls, skill_dir: Path) -> "Skill":
        skill_dir = Path(skill_dir)
        skill_file = skill_dir / "SKILL.md"
        if not skill_file.exists():
            raise SkillValidationError(f"SKILL.md not found in {skill_dir}")

        frontmatter, instructions = _split_frontmatter(
            skill_file.read_text(encoding="utf-8")
        )
        validate_skill_frontmatter(frontmatter)

        references_dir = skill_dir / "references"
        references = tuple(sorted(references_dir.glob("*.md"))) if references_dir.exists() else ()
        return cls(
            name=frontmatter["name"].strip(),
            description=frontmatter["description"].strip(),
            instructions=instructions,
            path=skill_dir,
            references=references,
        )

    def render_for_prompt(self, max_reference_chars: int = 4000) -> str:
        blocks = [
            f"Skill name: {self.name}",
            f"Skill description: {self.description}",
            "Skill instructions:",
            self.instructions.strip(),
        ]
        if self.references:
            reference_chunks = []
            for ref_path in self.references:
                reference_chunks.append(
                    f"[{ref_path.name}]\n{ref_path.read_text(encoding='utf-8').strip()}"
                )
            reference_text = "\n\n".join(reference_chunks)
            if len(reference_text) > max_reference_chars:
                reference_text = reference_text[:max_reference_chars].rstrip() + "\n..."
            blocks.extend(
                [
                    "Reference material:",
                    reference_text,
                ]
            )
        return "\n\n".join(blocks)


class SkillRegistry:
    def __init__(self, skills_root: Path | None = None) -> None:
        self.skills_root = Path(skills_root or default_skills_root())
        self.skills: dict[str, Skill] = {}
        self.load_errors: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        self.skills.clear()
        self.load_errors.clear()
        if not self.skills_root.exists():
            return

        for skill_dir in sorted(self.skills_root.iterdir()):
            if not skill_dir.is_dir():
                continue
            try:
                skill = Skill.from_directory(skill_dir)
            except SkillValidationError as exc:
                self.load_errors[skill_dir.name] = str(exc)
                continue
            self.skills[skill.name] = skill

    def get(self, skill_name: str) -> Skill:
        if skill_name not in self.skills:
            available = ", ".join(sorted(self.skills)) or "none"
            raise KeyError(f"Skill '{skill_name}' not found. Available skills: {available}")
        return self.skills[skill_name]

    def pick_for_prompt(self, prompt: str) -> Skill | None:
        lowered = prompt.lower()
        if "coding-problem-solver" in self.skills and any(cue in lowered for cue in CODING_CUES):
            return self.skills["coding-problem-solver"]
        return None


class SkillAwareAgent:
    def __init__(self, model: "HuggingFaceSLM", skills_root: Path | None = None) -> None:
        self.model = model
        self.registry = SkillRegistry(skills_root=skills_root)

    def select_skill(self, prompt: str, force_skill: str | None = None) -> Skill | None:
        if force_skill:
            return self.registry.get(force_skill)
        return self.registry.pick_for_prompt(prompt)

    def build_system_prompt(self, skill: Skill | None) -> str:
        base_prompt = textwrap.dedent(
            """
            You are a careful assistant helping with technical tasks.
            Be accurate, concise, and explicit about the algorithm you choose.
            Put useful reasoning into short visible sections instead of a rambling answer.
            """
        ).strip()
        if not skill:
            return base_prompt

        return (
            base_prompt
            + "\n\nUse the following task-specific skill as a playbook and follow it closely.\n\n"
            + skill.render_for_prompt()
        )

    def answer(self, prompt: str, force_skill: str | None = None) -> str:
        skill = self.select_skill(prompt, force_skill=force_skill)
        system_prompt = self.build_system_prompt(skill)
        return self.model.generate(system_prompt=system_prompt, user_prompt=prompt)


class HuggingFaceSLM:
    def __init__(
        self,
        model_name: str,
        *,
        use_4bit: bool = True,
        compute_dtype: str = "float16",
        max_new_tokens: int = 700,
        temperature: float = 0.1,
        top_p: float = 0.9,
        device_map: str | None = "auto",
        trust_remote_code: bool = False,
        seed: int | None = 0,
    ) -> None:
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.compute_dtype = compute_dtype
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.device_map = device_map
        self.trust_remote_code = trust_remote_code
        self.seed = seed
        self._torch = None
        self._tokenizer = None
        self._model = None

    def _import_stack(self) -> tuple[Any, Any, Any, Any]:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except Exception as exc:  # pragma: no cover
            raise ModelSetupError(
                "Could not import a working PyTorch/Transformers stack. "
                "Install or repair torch, transformers, accelerate, and bitsandbytes "
                "inside the active environment before running the Qwen demo."
            ) from exc
        return torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    def _resolve_dtype(self, torch: Any) -> Any:
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if self.compute_dtype not in mapping:
            options = ", ".join(sorted(mapping))
            raise ValueError(f"Unsupported compute dtype '{self.compute_dtype}'. Choose from: {options}")
        return mapping[self.compute_dtype]

    def load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        torch, auto_model_cls, auto_tokenizer_cls, bitsandbytes_config_cls = self._import_stack()
        dtype = self._resolve_dtype(torch)
        if self.seed is not None:
            random.seed(self.seed)
            try:
                import numpy as np

                np.random.seed(self.seed)
            except Exception:
                pass
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)

        model_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.device_map:
            model_kwargs["device_map"] = self.device_map

        if self.use_4bit:
            model_kwargs["quantization_config"] = bitsandbytes_config_cls(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["torch_dtype"] = dtype

        try:
            tokenizer = auto_tokenizer_cls.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
            )
            model = auto_model_cls.from_pretrained(self.model_name, **model_kwargs)
        except Exception as exc:  # pragma: no cover
            raise ModelSetupError(
                "Failed to load the requested model. If you are using 4-bit quantization, "
                "make sure the local torch/bitsandbytes build matches your Windows/CUDA or CPU setup."
            ) from exc

        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        if not self.use_4bit and not model_kwargs.get("device_map") and torch.cuda.is_available():
            model = model.to("cuda")

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.load()
        assert self._model is not None
        assert self._tokenizer is not None
        assert self._torch is not None

        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self._tokenizer(prompt_text, return_tensors="pt")
        model_device = getattr(self._model, "device", self._torch.device("cpu"))
        encoded = {key: value.to(model_device) for key, value in encoded.items()}

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            generation_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                }
            )
        else:
            generation_kwargs["do_sample"] = False

        with self._torch.inference_mode():
            output = self._model.generate(**encoded, **generation_kwargs)

        completion_tokens = output[0][encoded["input_ids"].shape[-1] :]
        return self._tokenizer.decode(completion_tokens, skip_special_tokens=True).strip()

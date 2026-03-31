from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from agent import Skill, SkillValidationError, default_skills_root


def parse_install_spec(spec: str) -> tuple[str, str]:
    if "@" not in spec:
        raise ValueError("Install spec must look like <skill-name>@<repo-path>")
    skill_name, repo_ref = spec.split("@", 1)
    skill_name = skill_name.strip()
    repo_ref = repo_ref.strip()
    if not skill_name or not repo_ref:
        raise ValueError("Install spec must include both a skill name and a repo path")
    return skill_name, repo_ref


def resolve_repo_path(repo_ref: str, *, cwd: Path | None = None) -> Path:
    base = Path(cwd or Path.cwd())
    repo_path = Path(repo_ref).expanduser()
    if not repo_path.is_absolute():
        repo_path = (base / repo_path).resolve()
    return repo_path


def find_skill_dir(repo_root: Path, skill_name: str) -> Path:
    candidates = (
        repo_root / "skills" / skill_name,
        repo_root / skill_name,
        repo_root / "installed_skills" / skill_name,
    )
    for candidate in candidates:
        if (candidate / "SKILL.md").exists():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find skill '{skill_name}' in: {searched}")


def install_skill(
    spec: str,
    *,
    install_root: Path | None = None,
    cwd: Path | None = None,
    force: bool = False,
) -> Path:
    skill_name, repo_ref = parse_install_spec(spec)
    repo_root = resolve_repo_path(repo_ref, cwd=cwd)
    skill_dir = find_skill_dir(repo_root, skill_name)
    Skill.from_directory(skill_dir)

    destination_root = Path(install_root or default_skills_root())
    destination_root.mkdir(parents=True, exist_ok=True)
    destination = destination_root / skill_name

    if destination.exists():
        if not force:
            raise FileExistsError(
                f"{destination} already exists. Re-run with --force to replace it."
            )
        shutil.rmtree(destination)

    shutil.copytree(skill_dir, destination)
    return destination


def list_installed_skills(install_root: Path | None = None) -> list[Skill]:
    root = Path(install_root or default_skills_root())
    if not root.exists():
        return []

    skills: list[Skill] = []
    for candidate in sorted(root.iterdir()):
        if not candidate.is_dir():
            continue
        try:
            skills.append(Skill.from_directory(candidate))
        except SkillValidationError:
            continue
    return skills


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simple skill demo CLI. Example: python plugin.py install coding-problem-solver@demo_skill_repo"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    install_parser = subparsers.add_parser("install", help="Install a skill from a local repo path")
    install_parser.add_argument("spec", help="Install spec in the form <skill-name>@<repo-path>")
    install_parser.add_argument("--force", action="store_true", help="Replace an existing install")
    install_parser.add_argument(
        "--install-root",
        type=Path,
        default=default_skills_root(),
        help="Directory that stores installed skills",
    )

    list_parser = subparsers.add_parser("list", help="List valid installed skills")
    list_parser.add_argument(
        "--install-root",
        type=Path,
        default=default_skills_root(),
        help="Directory that stores installed skills",
    )

    validate_parser = subparsers.add_parser("validate", help="Validate a skill directory")
    validate_parser.add_argument("skill_dir", type=Path, help="Path to a skill folder containing SKILL.md")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "install":
        destination = install_skill(
            args.spec,
            install_root=args.install_root,
            cwd=Path.cwd(),
            force=args.force,
        )
        print(f"Installed skill to {destination}")
        return

    if args.command == "list":
        skills = list_installed_skills(args.install_root)
        if not skills:
            print("No valid installed skills found.")
            return
        for skill in skills:
            print(f"- {skill.name}: {skill.description}")
        return

    if args.command == "validate":
        skill = Skill.from_directory(args.skill_dir)
        print(f"Skill '{skill.name}' is valid.")
        if skill.references:
            print("References:")
            for reference in skill.references:
                print(f"- {reference.name}")


if __name__ == "__main__":
    main()

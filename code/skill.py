#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: skills.py
Author: Miku
Date: 2026-11-25
Description: 技能（skill）的发现与读取。约定 skills/<name>/SKILL.md，
             name/description 写在文件开头 --- frontmatter 里。
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from tools import tool

# 技能根目录：项目根/skills
SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"


@dataclass
class Skill:
    name: str          # frontmatter 的 name，缺失时回退目录名
    description: str   # frontmatter 的 description，压成单行，缺失时为空
    dir: Path          # 技能目录，供后续读正文/脚本时作路径基准


def scan_skills(skills_dir: Path = SKILLS_DIR) -> list[Skill]:
    """扫描 skills/<name>/SKILL.md，汇总所有skill的 name 和 description"""
    skills: list[Skill] = []
    for path in sorted(skills_dir.glob("*/SKILL.md")):
        try:
            # 只切前两个 ---，正文里再有 --- 也不影响
            _, meta_text, _ = path.read_text(encoding="utf-8-sig").split("---", 2)
            meta = yaml.safe_load(meta_text)   # safe_load替代手写frontmatter解析
        except (ValueError, yaml.YAMLError) as e:  # 细节：可能没 frontmatter / YAML 写坏
            print(f"[skills] 跳过 {path}：{e}")
            continue
        skills.append(Skill(
            name=str(meta.get("name") or path.parent.name),
            # description 里可能有换行和多余空白，压成单行才适合放进 SP 清单
            description=" ".join(str(meta.get("description", "")).split()),
            dir=path.parent))
    return skills


def list_skills(skills_dir: Path = SKILLS_DIR) -> str:
    """把技能清单汇总成可拼进 system prompt 的文本；没有技能时返回空串"""
    return "\n".join(f"- {s.name}: {s.description}"
                     for s in scan_skills(skills_dir))


@tool("按名称读取某个技能的完整正文，返回技能目录绝对路径和正文")
def load_skill_body(name: str) -> str:
    """读取技能正文

    Args:
        name: 技能名称，即技能清单中每条冒号前的名字
    """
    skills = scan_skills()
    for s in skills:
        if s.name == name:
            # 去掉 frontmatter，只返回正文
            # utf-8-sig: Windows 上记事本存的 SKILL.md 带 BOM
            _, _, body = (s.dir / "SKILL.md").read_text(encoding="utf-8-sig").split("---", 2)
            # 细节：返回绝对路径便于后续一些脚本和文件资源的使用
            return f"技能目录：{s.dir}\n\n{body.strip()}"  
    return f"unknown skill: {name}；可用技能：{', '.join(s.name for s in skills)}"

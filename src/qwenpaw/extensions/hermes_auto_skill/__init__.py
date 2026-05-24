# -*- coding: utf-8 -*-
"""Hermes-style automatic skill evolution on the main agent (post-response stream).

After the user-facing turn completes, a second stream segment runs skill review
on the same session agent; ``skill_manage`` create/delete use tool-guard approval
(``/approve``). Applied via ``qwenpaw.extensions.hermes_auto_skill.bootstrap``.
"""

__all__: list[str] = []

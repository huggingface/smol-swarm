"""Resolve the same training template for filtering and supervised fine-tuning."""

import logging

from trl.chat_template_utils import get_training_chat_template

logger = logging.getLogger(__name__)


def set_training_template(tokenizer, *, assistant_only_loss=True, log=True):
    try:
        template = get_training_chat_template(tokenizer, require_prefix_preservation=True)
    except (ValueError, TypeError) as error:
        if log:
            logger.warning(
                "TRL could not resolve a prefix-preserving template. Checking the tokenizer's "
                "own template. Set chat_template_path to supply a training template."
            )
        if not tokenizer.chat_template:
            raise ValueError(
                "No chat template. Set chat_template_path in the SFT config."
            ) from error
        if not assistant_only_loss:
            return
        try:
            template = get_training_chat_template(tokenizer, require_prefix_preservation=False)
        except (ValueError, TypeError) as fallback_error:
            raise ValueError(
                "Assistant-only loss requires generation markers. Set chat_template_path "
                "to a template with {% generation %} blocks."
            ) from fallback_error
        if template is not None:
            tokenizer.chat_template = template
        return
    if template is not None:
        tokenizer.chat_template = template
        if log:
            print("Applied TRL's prefix-preserving training chat template", flush=True)

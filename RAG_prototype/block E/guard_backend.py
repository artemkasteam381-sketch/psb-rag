"""Необязательный локальный адаптер Guardrails. Правила определяет схема D."""

import os

from answer_schema import AnswerValidationError, validate_draft

os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
try:
    from guardrails import Guard
    from guardrails.settings import settings
    from guardrails.validators import FailResult, PassResult, Validator, register_validator
except ImportError as exc:
    raise RuntimeError("Для --guardrails установи зависимости из block E/requirements-guardrails.txt.") from exc


@register_validator(name="rag-e-draft-evidence", data_type="string")
class DraftEvidence(Validator):
    def validate(self, value, metadata):
        try:
            validate_draft(value, metadata["source_fragments"])
        except AnswerValidationError as exc:
            return FailResult(error_message=str(exc))
        return PassResult()


def check_with_guard(raw, chunks):
    settings.use_server = False
    guard = Guard.for_string(validators=[DraftEvidence(on_fail="reask")])
    guard.configure(allow_metrics_collection=False)
    outcome = guard.parse(llm_output=raw, metadata={"source_fragments": chunks}, num_reasks=0)
    if not outcome.validation_passed:
        # Отдаём тот же адрес поля и причину, что и обычный backend.
        validate_draft(raw, chunks)
        raise RuntimeError("Guardrails не подтвердил проверку. " + str(outcome.error or "См. окружение Guardrails."))

"""Validation-only checks for the optional synchronous vLLM search stop."""


def verify_search_stop_params(rollout):
    """Fail explicitly if an installed verl version ignores our stop settings."""
    params = getattr(rollout, "sampling_params", None)
    expected = {"stop": ["</search>"], "detokenize": True,
                "skip_special_tokens": True, "include_stop_str_in_output": True}
    for name, value in expected.items():
        actual = getattr(params, name, None)
        if actual != value:
            raise RuntimeError(
                f"Search early stop was not applied by the installed rollout: "
                f"sampling_params.{name}={actual!r}, expected {value!r}. "
                "Check the verl/vLLM version or set VAL_STOP_AT_SEARCH=false."
            )

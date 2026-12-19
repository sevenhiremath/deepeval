from deepeval.metrics import GEval
from deepeval.metrics.agent_loop_detection import AgentLoopDetectionMetric
from deepeval.metrics.g_eval import Rubric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams
from deepeval.test_run.cache import Cache, MetricConfiguration


class _StaticJudge(DeepEvalBaseLLM):
    def __init__(self):
        pass

    def load_model(self):
        return self

    def get_model_name(self):
        return "static-judge"

    def generate(self, prompt, schema=None):
        raise AssertionError("the cache comparison must not call the judge")

    async def a_generate(self, prompt, schema=None):
        raise AssertionError("the cache comparison must not call the judge")


LENIENT = [Rubric(score_range=(0, 10), expected_outcome="Any helpful reply.")]
STRICT = [
    Rubric(score_range=(0, 2), expected_outcome="No policy link."),
    Rubric(score_range=(3, 10), expected_outcome="Links the policy."),
]


def _geval(rubric=None):
    return GEval(
        name="Refund handling",
        criteria="Does the reply handle the refund request well?",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        rubric=rubric,
        model=_StaticJudge(),
    )


def _as_read_from_cache_file(configuration: MetricConfiguration):
    return MetricConfiguration.model_validate_json(
        configuration.model_dump_json()
    )


def test_changed_geval_rubric_does_not_reuse_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval(LENIENT))
    )

    assert not Cache.same_metric_configs(_geval(STRICT), cached)
    assert not Cache.same_metric_configs(_geval(), cached)


def test_same_geval_rubric_reuses_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval(STRICT))
    )

    assert Cache.same_metric_configs(_geval(STRICT), cached)


def test_geval_without_rubric_reuses_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval())
    )

    assert Cache.same_metric_configs(_geval(), cached)


def test_rubric_added_after_caching_does_not_reuse_cached_score():
    # Cache files written before the rubric was recorded look the same: the
    # entry has no rubric.
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval())
    )
    assert getattr(cached, "rubric", None) is None

    assert not Cache.same_metric_configs(_geval(STRICT), cached)


def test_agent_loop_detection_same_settings_reuses_cached_score():
    metric = AgentLoopDetectionMetric(
        repetition_threshold=7,
        similarity_threshold=0.9,
        check_tool_repetition=True,
        check_reasoning_stagnation=False,
        check_call_graph_cycles=True,
    )
    cached = _as_read_from_cache_file(Cache.create_metric_configuration(metric))

    same_metric = AgentLoopDetectionMetric(
        repetition_threshold=7,
        similarity_threshold=0.9,
        check_tool_repetition=True,
        check_reasoning_stagnation=False,
        check_call_graph_cycles=True,
    )
    assert Cache.same_metric_configs(same_metric, cached)


def test_agent_loop_detection_changed_settings_invalidate_cache():
    base = AgentLoopDetectionMetric(
        repetition_threshold=7,
        similarity_threshold=0.85,
        check_tool_repetition=True,
        check_reasoning_stagnation=True,
        check_call_graph_cycles=True,
    )
    cached = _as_read_from_cache_file(Cache.create_metric_configuration(base))

    assert not Cache.same_metric_configs(
        AgentLoopDetectionMetric(repetition_threshold=3), cached
    )
    assert not Cache.same_metric_configs(
        AgentLoopDetectionMetric(
            repetition_threshold=7, similarity_threshold=0.7
        ),
        cached,
    )
    assert not Cache.same_metric_configs(
        AgentLoopDetectionMetric(
            repetition_threshold=7, check_tool_repetition=False
        ),
        cached,
    )
    assert not Cache.same_metric_configs(
        AgentLoopDetectionMetric(
            repetition_threshold=7, check_reasoning_stagnation=False
        ),
        cached,
    )
    assert not Cache.same_metric_configs(
        AgentLoopDetectionMetric(
            repetition_threshold=7, check_call_graph_cycles=False
        ),
        cached,
    )


def test_agent_loop_detection_legacy_cache_entry_misses():
    # Legacy cache entries written before loop settings were stored omit all 5 fields.
    legacy = _as_read_from_cache_file(
        MetricConfiguration(threshold=0.5, include_reason=True)
    )
    assert not Cache.same_metric_configs(AgentLoopDetectionMetric(), legacy)

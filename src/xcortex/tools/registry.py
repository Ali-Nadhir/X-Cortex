from __future__ import annotations

from .base import BaseTool


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool identity: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)


def build_registry(settings) -> ToolRegistry:
    registry = ToolRegistry()
    tool: BaseTool
    backends = list(getattr(settings.models, "detector_backends", [])) or [settings.models.triage_backend]
    if "zeroshot" in backends:
        raise ValueError("MedSigLIP is reserved for reference retrieval, not the detector pool")
    allowed = {"anomalyclip", "chestxray", "biovil", "mobilenet", "none"}
    if len(set(backends)) != len(backends) or any(backend not in allowed for backend in backends):
        raise ValueError("Detector backends must be unique supported identities")
    if "none" in backends and len(backends) != 1:
        raise ValueError("Detector backend 'none' cannot be combined with other detectors")
    if settings.app.mode == "mock":
        from .mock_rag import MockRetrieval
        from .mock_segmentation import MockSegmentation
        from .mock_triage import MockTriage

        from .named_detector import NamedDetector
        for index, backend in enumerate(backend for backend in backends if backend != "none"):
            tool = MockTriage(settings)
            registry.register(NamedDetector(tool, backend, primary=index == 0) if len(backends) > 1 else tool)
        if settings.models.segmentation_enabled:
            registry.register(MockSegmentation(settings))
        if settings.rag.enabled:
            registry.register(MockRetrieval(settings))
        return registry
    from .rag_encoder import RAGRetrievalTool
    from .segmentation import SegmentationTool
    from .triage import TriageTool

    from .named_detector import NamedDetector
    for index, backend in enumerate(backend for backend in backends if backend != "none"):
        if backend == "anomalyclip":
            from .anomalyclip import AnomalyCLIPTool
            tool = AnomalyCLIPTool(settings)
        elif backend == "chestxray":
            from .chestxray import ChestXRayTool
            tool = ChestXRayTool(settings)
        elif backend == "biovil":
            from .biovil import BioViLTool
            tool = BioViLTool(settings)
        elif backend == "mobilenet":
            tool = TriageTool(settings)
        else:
            raise ValueError(f"Unsupported detector backend: {backend}")
        registry.register(NamedDetector(tool, backend, primary=index == 0) if len(backends) > 1 else tool)
    if settings.models.segmentation_enabled:
        registry.register(SegmentationTool(settings))
    if settings.rag.enabled:
        registry.register(RAGRetrievalTool(settings))
    return registry

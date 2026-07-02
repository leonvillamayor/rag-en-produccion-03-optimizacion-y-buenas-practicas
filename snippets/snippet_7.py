"""
production_rag_check.py
------------------------
Síntesis y checklist del Episodio 3: "Optimización y buenas prácticas".

Idea central del episodio:
    Un RAG optimizado NO es el que tiene el retriever más caro,
    sino aquel en el que CADA componente está BAJO CONTROL y MEDIDO.

Este módulo modela el "panel de producción" mínimo que debe acompañar
a un pipeline RAG antes deconsiderarlo listo para servir tráfico real.

Características:
- Sin dependencias externas (solo stdlib): portable y ejecutable en CI.
- Type hints en todo el código (PEP 604, PEP 585-friendly).
- Manejo explícito de errores y estados (PASS / WARN / FAIL).
- Reporte final serializable a JSON, ideal para un artículo o un runbook.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from statistics import mean
from typing import Any


# ---------------------------------------------------------------------------
# 1. Estados del checklist y métricas por componente
# ---------------------------------------------------------------------------
class CheckStatus(str, Enum):
    """Resultado estandarizado de cada comprobación."""
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class RetrieverMetrics:
    """Métricas mínimas que TODO retriever debe reportar en producción."""
    p50_latency_ms: float            # percentil 50 de latencia
    p95_latency_ms: float            # percentil 95
    recall_at_k: float               # recall@k sobre un set dorado
    index_size_mb: float             # tamaño del índice (proxy de costo)
    embeddings_model: str = "text-embedding-3-small"
    n_documents: int = 0


@dataclass
class RerankerMetrics:
    """Métricas del reranker (cross-encoder u otro). Es opcional pero medible."""
    enabled: bool = False
    delta_mrr: float = 0.0           # mejora en MRR frente al retriever solo
    added_latency_ms: float = 0.0    # latencia añadida al pipeline


@dataclass
class GeneratorMetrics:
    """Métricas del LLM generador: costo, latencia y configuración."""
    model: str = "gpt-4o-mini"
    avg_input_tokens: int = 0
    avg_output_tokens: int = 0
    avg_cost_per_query_usd: float = 0.0
    p95_latency_ms: float = 0.0
    temperature: float = 0.0        # 0 = determinista, >0 = creativo


@dataclass
class EvalMetrics:
    """Métricas de evaluación offline (RAGAS-style) sobre un golden set."""
    faithfulness: float = 0.0       # ¿la respuesta se apoya en el contexto?
    answer_relevance: float = 0.0   # ¿responde a la pregunta?
    context_precision: float = 0.0  # ¿los chunks recuperados son útiles?
    sample_size: int = 0


@dataclass
class ChecklistItem:
    """Una línea del checklist: descripción + estado + valor observado."""
    name: str
    status: CheckStatus
    observed: Any
    threshold: Any
    note: str = ""


@dataclass
class RAGPipelineReport:
    """Informe consolidado: todos los chequeos + veredicto global."""
    pipeline_name: str
    items: list[ChecklistItem] = field(default_factory=list)
    overall: CheckStatus = CheckStatus.FAIL

    def to_json(self, indent: int = 2) -> str:
        """Serializa el reporte para guardarlo como evidencia o mostrarlo."""
        payload = asdict(self)
        # Enum -> str para que el JSON sea limpio
        payload["items"] = [
            {**asdict(it), "status": it.status.value} for it in self.items
        ]
        payload["overall"] = self.overall.value
        return json.dumps(payload, indent=indent, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 2. Umbrales de producción (los "límites del contrato" del pipeline)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProductionThresholds:
    """Umbrales aceptables antes de promover un pipeline a producción.

    Son valores de partida razonables para RAGs conversacionales.
    Ajústalos a tu dominio (legal, médico, soporte, etc.).
    """
    # Retriever
    retriever_p95_latency_ms_max: float = 300.0
    retriever_recall_at_k_min: float = 0.80
    # Generador
    generator_p95_latency_ms_max: float = 2500.0
    generator_avg_cost_usd_max: float = 0.02
    # Calidad
    faithfulness_min: float = 0.85
    answer_relevance_min: float = 0.80
    context_precision_min: float = 0.75
    eval_sample_size_min: int = 100
    # Reranker
    reranker_delta_mrr_min: float = 0.05   # 5% mínimo de mejora


# ---------------------------------------------------------------------------
# 3. El checker: una comprobación por cada dimensión crítica
# ---------------------------------------------------------------------------
class ProductionReadinessChecker:
    """Evalúa un pipeline RAG contra los umbrales de producción."""

    def __init__(self, thresholds: ProductionThresholds | None = None) -> None:
        self.thresholds = thresholds or ProductionThresholds()
        self.report = RAGPipelineReport(pipeline_name="(unnamed)")

    # --- Helpers ----------------------------------------------------------
    @staticmethod
    def _check(
        name: str, observed: Any, threshold: Any,
        ok: bool, soft_ok: bool, note: str = "",
    ) -> ChecklistItem:
        """Crea una ChecklistItem derivando el estado (PASS/WARN/FAIL)."""
        status = CheckStatus.PASS if ok else (CheckStatus.WARN if soft_ok else CheckStatus.FAIL)
        return ChecklistItem(name, status, observed, threshold, note)

    # --- Comprobaciones individuales -------------------------------------
    def check_retriever(self, m: RetrieverMetrics) -> None:
        t = self.thresholds
        self.report.items.append(self._check(
            "retriever.p95_latency_ms",
            observed=m.p95_latency_ms, threshold=f"<={t.retriever_p95_latency_ms_max}",
            ok=m.p95_latency_ms <= t.retriever_p95_latency_ms_max,
            soft_ok=m.p95_latency_ms <= t.retriever_p95_latency_ms_max * 1.25,
            note="Latencia p95 del retriever (sin red del cliente).",
        ))
        self.report.items.append(self._check(
            "retriever.recall_at_k",
            observed=m.recall_at_k, threshold=f">={t.retriever_recall_at_k_min}",
            ok=m.recall_at_k >= t.retriever_recall_at_k_min,
            soft_ok=m.recall_at_k >= t.retriever_recall_at_k_min - 0.05,
            note="Recall@k sobre el golden set. Mide '¿aparecen los docs correctos?'.",
        ))

    def check_reranker(self, m: RerankerMetrics) -> None:
        t = self.thresholds
        if not m.enabled:
            self.report.items.append(ChecklistItem(
                "reranker",
                CheckStatus.WARN, "disabled", "enabled",
                "Sin reranker. Aceptable en dominios simples; no lo es en legales/médicos.",
            ))
            return
        self.report.items.append(self._check(
            "reranker.delta_mrr",
            observed=m.delta_mrr, threshold=f">={t.reranker_delta_mrr_min}",
            ok=m.delta_mrr >= t.reranker_delta_mrr_min,
            soft_ok=m.delta_mrr >= 0.0,  # al menos que no empeore
            note="Mejora de MRR introducida por el reranker.",
        ))

    def check_generator(self, m: GeneratorMetrics) -> None:
        t = self.thresholds
        self.report.items.append(self._check(
            "generator.p95_latency_ms",
            observed=m.p95_latency_ms, threshold=f"<={t.generator_p95_latency_ms_max}",
            ok=m.p95_latency_ms <= t.generator_p95_latency_ms_max,
            soft_ok=m.p95_latency_ms <= t.generator_p95_latency_ms_max * 1.25,
            note="Latencia p95 del LLM (incluye red del proveedor).",
        ))
        self.report.items.append(self._check(
            "generator.avg_cost_per_query_usd",
            observed=m.avg_cost_per_query_usd, threshold=f"<={t.generator_avg_cost_usd_max}",
            ok=m.avg_cost_per_query_usd <= t.generator_avg_cost_usd_max,
            soft_ok=m.avg_cost_per_query_usd <= t.generator_avg_cost_usd_max * 1.25,
            note="Costo medio por consulta. Crítico paraUnit Economics.",
        ))
        # Determinismo vs creatividad
        self.report.items.append(ChecklistItem(
            "generator.temperature",
            CheckStatus.PASS if m.temperature <= 0.2 else CheckStatus.WARN,
            m.temperature, "<=0.2",
            "Temperatura baja = respuestas más estables y evaluables.",
        ))

    def check_evaluation(self, m: EvalMetrics) -> None:
        t = self.thresholds
        for name, observed, thr, ok, soft in [
            ("eval.faithfulness",      m.faithfulness,      t.faithfulness_min,
             m.faithfulness >= t.faithfulness_min,
             m.faithfulness >= t.faithfulness_min - 0.05),
            ("eval.answer_relevance",  m.answer_relevance,  t.answer_relevance_min,
             m.answer_relevance >= t.answer_relevance_min,
             m.answer_relevance >= t.answer_relevance_min - 0.05),
            ("eval.context_precision", m.context_precision, t.context_precision_min,
             m.context_precision >= t.context_precision_min,
             m.context_precision >= t.context_precision_min - 0.05),
        ]:
            self.report.items.append(self._check(
                name, observed, f">={thr}", ok, soft,
                "Métrica RAGAS-style sobre golden set.",
            ))
        # Tamaño muestral mínimo
        self.report.items.append(self._check(
            "eval.sample_size",
            observed=m.sample_size, threshold=f">={t.eval_sample_size_min}",
            ok=m.sample_size >= t.eval_sample_size_min,
            soft_ok=m.sample_size >= t.eval_sample_size_min // 2,
            note="Muestras mínimas para que las métricas seanestadísticamente útiles.",
        ))

    # --- Veredicto final --------------------------------------------------
    def finalize(self) -> RAGPipelineReport:
        """Recorre los items y decide el estado global del pipeline."""
        # Política: si hay algún FAIL -> FAIL; si solo WARNs -> WARN; todo PASS -> PASS.
        statuses = [it.status for it in self.report.items]
        if CheckStatus.FAIL in statuses:
            self.report.overall = CheckStatus.FAIL
        elif CheckStatus.WARN in statuses:
            self.report.overall = CheckStatus.WARN
        else:
            self.report.overall = CheckStatus.PASS
        return self.report


# ---------------------------------------------------------------------------
# 4. Helper "todo en uno": dado un pipeline, devuelve el informe
# ---------------------------------------------------------------------------
def build_checklist(
    pipeline_name: str,
    retriever: RetrieverMetrics,
    reranker: RerankerMetrics,
    generator: GeneratorMetrics,
    evaluation: EvalMetrics,
    thresholds: ProductionThresholds | None = None,
) -> RAGPipelineReport:
    """Atajo: ejecuta todas las comprobaciones y devuelve el reporte final."""
    checker = ProductionReadinessChecker(thresholds)
    checker.report.pipeline_name = pipeline_name
    checker.check_retriever(retriever)
    checker.check_reranker(reranker)
    checker.check_generator(generator)
    checker.check_evaluation(evaluation)
    return checker.finalize()


# ---------------------------------------------------------------------------
# 5. Demo ejecutable: un pipeline "casi listo" para mostrar el reporte
# ---------------------------------------------------------------------------
def _demo() -> None:
    """Simula un pipeline con métricas realistas (algunas PASS, otras WARN).

    No requiere claves de API ni servicios externos: solo imprime el JSON.
    """
    retriever = RetrieverMetrics(
        p50_latency_ms=45.0,
        p95_latency_ms=185.0,         # PASS (< 300ms)
        recall_at_k=0.82,             # PASS (>= 0.80)
        index_size_mb=620.0,
        n_documents=120_000,
    )
    reranker = RerankerMetrics(
        enabled=True,
        delta_mrr=0.03,               # WARN (mejora < 5%)
        added_latency_ms=120.0,
    )
    generator = GeneratorMetrics(
        model="gpt-4o-mini",
        avg_input_tokens=850,
        avg_output_tokens=220,
        avg_cost_per_query_usd=0.012, # PASS
        p95_latency_ms=2400.0,        # PASS (apurado)
        temperature=0.1,
    )
    evaluation = EvalMetrics(
        faithfulness=0.91,            # PASS
        answer_relevance=0.78,        # WARN (0.80 - 0.05)
        context_precision=0.81,       # PASS
        sample_size=140,              # PASS
    )

    report = build_checklist(
        pipeline_name="support-bot-eu-v3",
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        evaluation=evaluation,
    )

    print(f"\n=== Production Readiness Report: {report.pipeline_name} ===")
    print(f"Veredicto global: {report.overall.value}\n")
    for it in report.items:
        print(f"[{it.status.value}] {it.name}: "
              f"obs={it.observed} (umbral {it.threshold})  — {it.note}")

    # Exportable a un artefacto en tu runbook / CI
    print("\n--- JSON serializable (para PR, runbook o dashboard) ---")
    print(report.to_json())


if __name__ == "__main__":
    _demo()
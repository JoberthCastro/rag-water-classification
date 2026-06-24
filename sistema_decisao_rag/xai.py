from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

ArrayLike = np.ndarray | pd.DataFrame | pd.Series


@dataclass(frozen=True)
class FeatureImpacto:
    feature: str
    impacto: float
    valor_medido: float


@dataclass(frozen=True)
class ExplicacaoAnomalia:
    classificacao: str
    feature_principal: FeatureImpacto
    top3_features: list[FeatureImpacto]

    def para_rag(self) -> dict[str, Any]:
        return {
            "classificacao": self.classificacao,
            "feature_principal": asdict(self.feature_principal),
            "top3_features": [asdict(f) for f in self.top3_features],
        }


def extrair_anomalia_local(
    modelo: XGBClassifier,
    amostra_escalonada: ArrayLike,
    amostra_bruta: pd.DataFrame,
    nomes_features: list[str],
    mapeamento_classes: dict[int, str],
) -> ExplicacaoAnomalia:

    matriz = _para_matriz(amostra_escalonada, nomes_features)

    predicao = modelo.predict(matriz)
    classe_predita = int(predicao[0])

    classificacao = mapeamento_classes.get(
        classe_predita,
        "Desconhecida",
    )

    explainer = shap.Explainer(modelo)
    shap_values = explainer(matriz)

    values = shap_values.values

    # Multiclasse
    if values.ndim == 3:
        pesos = values[0, :, classe_predita]

    # Binário
    elif values.ndim == 2:
        pesos = values[0]

    else:
        raise RuntimeError(
            f"Formato SHAP inesperado: {values.shape}"
        )

    indices_top3 = np.argsort(np.abs(pesos))[-3:][::-1]

    top3_features: list[FeatureImpacto] = []

    for idx in indices_top3:

        feature = nomes_features[idx]

        top3_features.append(
            FeatureImpacto(
                feature=feature,
                impacto=float(pesos[idx]),
                valor_medido=float(
                    amostra_bruta.iloc[0][feature]
                ),
            )
        )

    return ExplicacaoAnomalia(
        classificacao=classificacao,
        feature_principal=top3_features[0],
        top3_features=top3_features,
    )


def _para_matriz(
    amostra: ArrayLike,
    nomes_features: list[str],
) -> np.ndarray:

    if isinstance(amostra, pd.DataFrame):

        if list(amostra.columns) != nomes_features:
            amostra = amostra[nomes_features]

        return amostra.to_numpy(dtype=np.float64)

    if isinstance(amostra, pd.Series):

        return (
            amostra.reindex(nomes_features)
            .to_numpy(dtype=np.float64)
            .reshape(1, -1)
        )

    array = np.asarray(amostra, dtype=np.float64)

    if array.ndim == 1:
        return array.reshape(1, -1)

    if array.ndim == 2 and array.shape[0] == 1:
        return array

    raise ValueError(
        "A amostra deve possuir shape "
        "(n_features,) ou (1, n_features)."
    )
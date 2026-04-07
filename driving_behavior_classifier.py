"""
=============================================================================
  Driving Behavior Classifier (SBA-VISSIM)
  Algoritmo supervisionado de classificação do comportamento viário
  com base em medidas proativas de segurança (TTC, DHW, THW, etc.)

  Arquitetura:
    - DrivingFeatureExtractor  : engenharia de features de segurança viária
    - BehaviorLabel            : taxonomia de comportamentos
    - SBAAgent                 : agente baseado em simulação (Simulation-Based Agent)
    - DrivingBehaviorClassifier: pipeline de aprendizado supervisionado
    - VISSIMInterface          : interface COM/arquivo com o PTV VISSIM
    - CalibrationLoop          : laço de calibração iterativa
=============================================================================
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. TAXONOMIA DE COMPORTAMENTO
# ---------------------------------------------------------------------------

class BehaviorLabel(IntEnum):
    """
    Classes de comportamento viário derivadas de limiares de segurança.

    Referência de TTC (Time-to-Collision):
      Peril    : TTC < 1.5 s   — iminente colisão
      Aggressive: 1.5 ≤ TTC < 3 s — condução agressiva
      Cautious : 3 ≤ TTC < 5 s  — condução cautelosa
      Safe     : TTC ≥ 5 s      — condução segura
    """
    SAFE       = 0
    CAUTIOUS   = 1
    AGGRESSIVE = 2
    PERIL      = 3

    @classmethod
    def from_ttc(cls, ttc: float) -> "BehaviorLabel":
        if ttc >= 5.0:
            return cls.SAFE
        if ttc >= 3.0:
            return cls.CAUTIOUS
        if ttc >= 1.5:
            return cls.AGGRESSIVE
        return cls.PERIL


# ---------------------------------------------------------------------------
# 2. ENGENHARIA DE FEATURES DE SEGURANÇA VIÁRIA
# ---------------------------------------------------------------------------

@dataclass
class TrajectoryPoint:
    """Snapshot cinemático de um veículo em um instante t."""
    t:          float          # tempo (s)
    v:          float          # velocidade do sujeito (m/s)
    v_lead:     float          # velocidade do veículo líder (m/s)
    gap:        float          # lacuna espacial dianteira (m)
    accel:      float          # aceleração (m/s²)
    lane:       int   = 1      # faixa atual
    lane_change: bool = False  # manobra de troca de faixa em andamento


class DrivingFeatureExtractor:
    """
    Calcula medidas proativas de segurança a partir de trajetórias.

    Medidas implementadas
    ---------------------
    TTC   Time-to-Collision          gap / (v - v_lead)    [s]
    DHW   Distance Headway           gap                   [m]
    THW   Time Headway               gap / v               [s]
    DRAC  Deceleration Rate to Avoid Collision  (v-v_lead)²/2·gap  [m/s²]
    PSD   Proportion of Stopping Distance       DRAC / MSD
    jerk  Derivada da aceleração     Δaccel/Δt             [m/s³]
    """

    MAX_SAFE_DECEL: float = 7.84   # m/s² (0.8 g — AASHTO)
    TTC_CAP:        float = 10.0   # cap para TTC muito alto (sem conflito)
    SMALL_EPS:      float = 1e-6

    def compute(self, pts: List[TrajectoryPoint]) -> pd.DataFrame:
        rows = []
        for i, p in enumerate(pts):
            rel_v = p.v - p.v_lead             # velocidade relativa de aproximação
            gap   = max(p.gap, self.SMALL_EPS)

            # TTC (indefinido se rel_v ≤ 0 — veículos se afastando)
            if rel_v > self.SMALL_EPS:
                ttc = min(gap / rel_v, self.TTC_CAP)
            else:
                ttc = self.TTC_CAP

            # THW
            thw = gap / max(p.v, self.SMALL_EPS)

            # DRAC
            drac = (rel_v ** 2) / (2.0 * gap) if rel_v > 0 else 0.0

            # PSD (Proportion of Stopping Distance)
            psd = drac / self.MAX_SAFE_DECEL

            # Jerk (derivada da aceleração)
            if i > 0:
                dt   = pts[i].t - pts[i - 1].t
                jerk = (p.accel - pts[i - 1].accel) / max(dt, self.SMALL_EPS)
            else:
                jerk = 0.0

            rows.append({
                "t":           p.t,
                "v":           p.v,
                "v_lead":      p.v_lead,
                "gap":         gap,
                "accel":       p.accel,
                "rel_v":       rel_v,
                "ttc":         ttc,
                "dhw":         gap,
                "thw":         thw,
                "drac":        drac,
                "psd":         psd,
                "jerk":        jerk,
                "lane_change": int(p.lane_change),
                "label":       BehaviorLabel.from_ttc(ttc).value,
            })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. GERADOR DE DADOS SINTÉTICOS (para treinamento / demonstração)
# ---------------------------------------------------------------------------

class SyntheticTrajectoryGenerator:
    """
    Gera trajetórias sintéticas com rótulos comportamentais conhecidos.
    Útil antes de se dispor de dados reais do VISSIM ou de campo.
    """

    RNG = np.random.default_rng(42)

    @classmethod
    def generate(cls, n_scenarios: int = 2000, dt: float = 0.1) -> pd.DataFrame:
        extractor = DrivingFeatureExtractor()
        all_dfs   = []

        for _ in range(n_scenarios):
            behavior = cls.RNG.choice(list(BehaviorLabel), p=[0.40, 0.30, 0.20, 0.10])
            behavior = BehaviorLabel(int(behavior))
            pts      = cls._scenario(behavior, dt)
            df       = extractor.compute(pts)
            # sobrescreve rótulo com o comportamento programado (ground truth)
            df["label"] = behavior.value
            all_dfs.append(df)

        return pd.concat(all_dfs, ignore_index=True)

    @classmethod
    def _scenario(cls, beh: BehaviorLabel, dt: float) -> List[TrajectoryPoint]:
        t_total = 5.0   # segundos de trajetória
        n       = int(t_total / dt)

        # parâmetros por comportamento
        params = {
            BehaviorLabel.SAFE:       dict(v_mu=25, v_std=3, gap_mu=40, gap_std=5,  a_std=0.3),
            BehaviorLabel.CAUTIOUS:   dict(v_mu=22, v_std=4, gap_mu=20, gap_std=4,  a_std=0.6),
            BehaviorLabel.AGGRESSIVE: dict(v_mu=30, v_std=5, gap_mu=10, gap_std=3,  a_std=1.2),
            BehaviorLabel.PERIL:      dict(v_mu=32, v_std=6, gap_mu= 4, gap_std=1,  a_std=2.0),
        }
        p = params[beh]
        pts = []
        v      = float(np.clip(cls.RNG.normal(p["v_mu"],  p["v_std"]),  5, 40))
        gap    = float(np.clip(cls.RNG.normal(p["gap_mu"], p["gap_std"]), 1, 80))
        v_lead = float(np.clip(v - cls.RNG.uniform(0, 3), 3, 38))
        accel  = float(cls.RNG.normal(0, p["a_std"]))

        for i in range(n):
            accel_new = float(np.clip(accel + cls.RNG.normal(0, p["a_std"] * 0.3), -6, 4))
            v         = float(np.clip(v + accel_new * dt, 1, 45))
            gap       = float(np.clip(gap + (v_lead - v) * dt + cls.RNG.normal(0, 0.2), 0.5, 100))
            pts.append(TrajectoryPoint(
                t=round(i * dt, 3), v=v, v_lead=v_lead,
                gap=gap, accel=accel_new,
                lane_change=cls.RNG.random() < 0.05,
            ))
            accel = accel_new
        return pts


# ---------------------------------------------------------------------------
# 4. AGENTE SBA (Simulation-Based Agent)
# ---------------------------------------------------------------------------

@dataclass
class SBAParameters:
    """
    Parâmetros do agente SBA compatíveis com o modelo Wiedemann-99 do VISSIM.

    ax   : distância de parada desejada adicional            [m]
    bxadd: fator aditivo de distância de segurança           [m]
    bxmult: fator multiplicativo de distância de segurança
    ccDecel: desaceleração máxima de 'ação' estimada         [m/s²]
    v_des: velocidade desejada                               [m/s]
    """
    ax:      float = 1.5
    bxadd:   float = 2.0
    bxmult:  float = 3.0
    ccDecel: float = -4.0
    v_des:   float = 13.9    # ~50 km/h


class SBAAgent:
    """
    Agente baseado em simulação que encapsula o classificador de comportamento
    e atualiza seus parâmetros internos (Wiedemann-99) de acordo com o perfil
    classificado.

    O agente mantém um buffer de trajetória e classifica o comportamento atual
    a cada chamada de `step()`.
    """

    # Mapeamento comportamento → ajuste de parâmetros W99
    BEHAVIOR_PARAMS: Dict[BehaviorLabel, SBAParameters] = {
        BehaviorLabel.SAFE:       SBAParameters(ax=2.0, bxadd=3.0, bxmult=4.0, ccDecel=-3.0, v_des=13.9),
        BehaviorLabel.CAUTIOUS:   SBAParameters(ax=1.5, bxadd=2.5, bxmult=3.5, ccDecel=-4.0, v_des=11.1),
        BehaviorLabel.AGGRESSIVE: SBAParameters(ax=1.0, bxadd=1.5, bxmult=2.5, ccDecel=-5.5, v_des=16.7),
        BehaviorLabel.PERIL:      SBAParameters(ax=0.5, bxadd=0.5, bxmult=1.5, ccDecel=-7.5, v_des=20.0),
    }

    def __init__(
        self,
        agent_id: int,
        classifier: "DrivingBehaviorClassifier",
        initial_behavior: BehaviorLabel = BehaviorLabel.SAFE,
    ):
        self.agent_id  = agent_id
        self.clf       = classifier
        self.behavior  = initial_behavior
        self.params    = self.BEHAVIOR_PARAMS[initial_behavior]
        self._traj_buf: List[TrajectoryPoint] = []
        self._history:  List[BehaviorLabel]   = []

    def step(self, pt: TrajectoryPoint) -> BehaviorLabel:
        """Recebe novo ponto de trajetória e atualiza comportamento."""
        self._traj_buf.append(pt)
        if len(self._traj_buf) > 50:
            self._traj_buf.pop(0)

        if len(self._traj_buf) >= 5:
            feats = self.clf.extract_features(self._traj_buf[-5:])
            label = BehaviorLabel(self.clf.predict_single(feats))
            self.behavior = label
            self.params   = self.BEHAVIOR_PARAMS[label]
            self._history.append(label)

        return self.behavior

    @property
    def dominant_behavior(self) -> BehaviorLabel:
        """Comportamento mais frequente no histórico recente (último 100 steps)."""
        if not self._history:
            return self.behavior
        window  = self._history[-100:]
        counts  = np.bincount([b.value for b in window], minlength=4)
        return BehaviorLabel(int(np.argmax(counts)))

    def to_vissim_params(self) -> Dict[str, float]:
        """Exporta parâmetros no formato aceito pela interface VISSIM."""
        p = self.params
        return {
            "W99_CC0": p.ax,
            "W99_CC1": p.bxadd,
            "W99_CC2": p.bxmult,
            "W99_CC3": p.ccDecel,
            "DesiredSpeed_ms": p.v_des,
        }


# ---------------------------------------------------------------------------
# 5. PIPELINE DE CLASSIFICAÇÃO SUPERVISIONADA
# ---------------------------------------------------------------------------

class DrivingBehaviorClassifier:
    """
    Pipeline de aprendizado supervisionado para classificação de comportamento.

    Modelo padrão: GradientBoostingClassifier (robusto, sem necessidade de
    normalização, bom para features de segurança com distribuições assimétricas).
    O pipeline inclui RobustScaler para mitigar outliers de TTC extremo.

    Features usadas
    ---------------
    ttc, thw, dhw, drac, psd, rel_v, v, accel, jerk, lane_change
    """

    FEATURE_COLS = ["ttc", "thw", "dhw", "drac", "psd",
                    "rel_v", "v", "accel", "jerk", "lane_change"]

    def __init__(
        self,
        model_type: str = "gradient_boosting",
        random_state: int = 42,
    ):
        self._extractor = DrivingFeatureExtractor()
        self.model_type = model_type
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.feature_importances_: Optional[pd.Series] = None
        self._trained = False

    # ---- construção do pipeline ----------------------------------------

    def _build_pipeline(self) -> Pipeline:
        if self.model_type == "gradient_boosting":
            clf = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.8,
                min_samples_leaf=10,
                random_state=self.random_state,
            )
        else:
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=self.random_state,
            )

        return Pipeline([
            ("scaler", RobustScaler()),
            ("clf",    clf),
        ])

    # ---- treinamento -------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "DrivingBehaviorClassifier":
        """Treina o classificador a partir de um DataFrame com coluna 'label'."""
        X = df[self.FEATURE_COLS].values
        y = df["label"].values.astype(int)

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X, y)

        # importância de features
        raw_clf = self.pipeline.named_steps["clf"]
        if hasattr(raw_clf, "feature_importances_"):
            self.feature_importances_ = pd.Series(
                raw_clf.feature_importances_,
                index=self.FEATURE_COLS,
            ).sort_values(ascending=False)

        self._trained = True
        log.info("Modelo treinado com %d amostras.", len(y))
        return self

    # ---- avaliação ---------------------------------------------------------

    def evaluate(self, df: pd.DataFrame) -> Dict:
        """Retorna métricas no conjunto de teste."""
        self._check_trained()
        X = df[self.FEATURE_COLS].values
        y = df["label"].values.astype(int)
        y_pred = self.pipeline.predict(X)

        report = classification_report(
            y, y_pred,
            target_names=[b.name for b in BehaviorLabel],
            output_dict=True,
        )
        cm = confusion_matrix(y, y_pred)

        # validação cruzada estratificada
        cv_scores = cross_val_score(
            self.pipeline, X, y,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state),
            scoring="f1_macro",
        )

        results = {
            "classification_report": report,
            "confusion_matrix": cm,
            "cv_f1_macro_mean": cv_scores.mean(),
            "cv_f1_macro_std":  cv_scores.std(),
        }
        return results

    # ---- inferência --------------------------------------------------------

    def predict_single(self, features: np.ndarray) -> int:
        self._check_trained()
        return int(self.pipeline.predict(features.reshape(1, -1))[0])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self._check_trained()
        return self.pipeline.predict_proba(df[self.FEATURE_COLS].values)

    def extract_features(self, pts: List[TrajectoryPoint]) -> np.ndarray:
        df  = self._extractor.compute(pts)
        row = df[self.FEATURE_COLS].mean().values   # agrega janela temporal
        return row

    # ---- persistência ------------------------------------------------------

    def save(self, path: str | Path = "sba_classifier.pkl") -> None:
        self._check_trained()
        joblib.dump(self, path)
        log.info("Modelo salvo em: %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "DrivingBehaviorClassifier":
        obj = joblib.load(path)
        log.info("Modelo carregado de: %s", path)
        return obj

    def _check_trained(self):
        if not self._trained:
            raise RuntimeError("Classifier not fitted. Call .fit() first.")


# ---------------------------------------------------------------------------
# 6. INTERFACE VISSIM
# ---------------------------------------------------------------------------

class VISSIMInterface:
    """
    Abstração da interface com o PTV VISSIM.

    Modos de operação
    -----------------
    'com'  : usa win32com.client para conectar ao VISSIM via COM
             (requer VISSIM instalado no Windows)
    'file' : exporta parâmetros calibrados em formato CSV/INP legível
             pelo VISSIM (compatível com sistemas não-Windows / CI)

    Parâmetros Wiedemann-99 mapeados
    --------------------------------
    CC0  standstill distance          [m]
    CC1  headway time                 [s]
    CC2  'following' variation        [m]
    CC3  threshold for entering 'following' state
    CC4/CC5  speed differences thresholds
    DesiredSpeed distribuição de velocidade desejada
    """

    W99_DEFAULTS = {
        "W99_CC0": 1.50, "W99_CC1": 0.90, "W99_CC2": 4.00,
        "W99_CC3": -8.0, "W99_CC4": -0.35, "W99_CC5": 0.35,
    }

    def __init__(self, mode: str = "file", vissim_path: str = ""):
        self.mode = mode
        self.vissim_path = vissim_path
        self._vissim_com = None

        if mode == "com":
            self._connect_com()

    # ---- conexão COM -------------------------------------------------------

    def _connect_com(self):
        try:
            import win32com.client as win32
            self._vissim_com = win32.Dispatch("VISSIM.Vissim")
            log.info("VISSIM conectado via COM.")
        except ImportError:
            log.warning("win32com não disponível. Usando modo 'file'.")
            self.mode = "file"
        except Exception as exc:
            log.warning("Falha ao conectar VISSIM COM: %s. Usando modo 'file'.", exc)
            self.mode = "file"

    # ---- calibração de parâmetros ------------------------------------------

    def apply_agent_params(
        self,
        agents: List[SBAAgent],
        vehicle_type_id: int = 100,
    ) -> pd.DataFrame:
        """
        Aplica parâmetros dos agentes SBA ao VISSIM.

        Retorna DataFrame com os parâmetros agregados aplicados.
        """
        records = []
        for ag in agents:
            row = {"agent_id": ag.agent_id, "behavior": ag.dominant_behavior.name}
            row.update(ag.to_vissim_params())
            records.append(row)

        df_params = pd.DataFrame(records)
        agg = df_params.drop(columns=["agent_id", "behavior"]).mean()

        if self.mode == "com" and self._vissim_com is not None:
            self._apply_com(agg, vehicle_type_id)
        else:
            self._apply_file(agg)

        return df_params

    def _apply_com(self, params: pd.Series, veh_type_id: int):
        """Aplica via API COM do VISSIM."""
        try:
            vt = self._vissim_com.Net.VehicleTypes.ItemByKey(veh_type_id)
            vt.SpeedDistribution.SetAttValue("DesSpeedDistr", params.get("DesiredSpeed_ms", 13.9) * 3.6)
            cf_model = vt.CarFollowingModel
            cf_model.SetAttValue("W99CC0", params.get("W99_CC0", 1.5))
            cf_model.SetAttValue("W99CC1", params.get("W99_CC1", 0.9))
            cf_model.SetAttValue("W99CC2", params.get("W99_CC2", 4.0))
            cf_model.SetAttValue("W99CC3", params.get("W99_CC3", -8.0))
            log.info("Parâmetros W99 aplicados via COM ao tipo de veículo %d.", veh_type_id)
        except Exception as exc:
            log.error("Erro ao aplicar parâmetros via COM: %s", exc)

    def _apply_file(self, params: pd.Series, out_path: str = "vissim_calibrated_params.csv"):
        """Exporta parâmetros calibrados para arquivo."""
        export = {**self.W99_DEFAULTS}
        export["W99_CC0"]          = float(params.get("W99_CC0",         export["W99_CC0"]))
        export["W99_CC1"]          = float(params.get("W99_CC1",         export["W99_CC1"]))
        export["W99_CC2"]          = float(params.get("W99_CC2",         export["W99_CC2"]))
        export["W99_CC3"]          = float(params.get("W99_CC3",         export["W99_CC3"]))
        export["DesiredSpeed_kmh"] = float(params.get("DesiredSpeed_ms", 13.9) * 3.6)

        df_out = pd.DataFrame([export])
        df_out.to_csv(out_path, index=False)
        log.info("Parâmetros calibrados exportados → %s", out_path)

    def load_network(self, inpx_path: str):
        """Carrega rede viária (.inpx) no VISSIM (modo COM)."""
        if self.mode == "com" and self._vissim_com is not None:
            self._vissim_com.LoadNet(inpx_path)
            log.info("Rede VISSIM carregada: %s", inpx_path)
        else:
            log.info("[file mode] LoadNet ignorado: %s", inpx_path)

    def run_simulation(self, sim_seconds: int = 3600):
        """Executa simulação VISSIM (modo COM)."""
        if self.mode == "com" and self._vissim_com is not None:
            self._vissim_com.Simulation.SetAttValue("SimPeriod", sim_seconds)
            self._vissim_com.Simulation.RunContinuous()
            log.info("Simulação VISSIM executada por %d s.", sim_seconds)
        else:
            log.info("[file mode] RunSimulation ignorado.")

    def collect_trajectories(self) -> Optional[pd.DataFrame]:
        """
        Coleta trajetórias da simulação via COM.
        Retorna None no modo 'file'.
        """
        if self.mode != "com" or self._vissim_com is None:
            log.info("[file mode] Nenhuma trajetória coletada.")
            return None

        records = []
        try:
            vehs = self._vissim_com.Net.Vehicles
            for veh in vehs:
                records.append({
                    "veh_id":  veh.AttValue("No"),
                    "t":       self._vissim_com.Simulation.AttValue("SimSec"),
                    "v":       veh.AttValue("Speed") / 3.6,
                    "lane":    veh.AttValue("Lane"),
                    "link":    veh.AttValue("Lane\\Link\\No"),
                })
        except Exception as exc:
            log.error("Erro ao coletar trajetórias: %s", exc)
        return pd.DataFrame(records) if records else None


# ---------------------------------------------------------------------------
# 7. LAÇO DE CALIBRAÇÃO ITERATIVA
# ---------------------------------------------------------------------------

class CalibrationLoop:
    """
    Laço iterativo de calibração dos parâmetros do VISSIM com base no
    comportamento classificado dos agentes SBA.

    Fluxo por iteração:
      1. Coleta trajetórias (VISSIM ou sintéticas)
      2. Classifica comportamento de cada agente
      3. Atualiza parâmetros W99 dos agentes
      4. Aplica parâmetros no VISSIM
      5. Avalia convergência via variância dos comportamentos
    """

    def __init__(
        self,
        classifier:       DrivingBehaviorClassifier,
        vissim:           VISSIMInterface,
        agents:           List[SBAAgent],
        max_iterations:   int = 10,
        convergence_tol:  float = 0.01,
    ):
        self.clf          = classifier
        self.vissim       = vissim
        self.agents       = agents
        self.max_iter     = max_iterations
        self.tol          = convergence_tol
        self.history:     List[Dict] = []

    def run(self) -> List[Dict]:
        log.info("Iniciando laço de calibração (%d iterações máx.).", self.max_iter)
        gen = SyntheticTrajectoryGenerator()

        for iteration in range(1, self.max_iter + 1):
            log.info("--- Iteração %d ---", iteration)

            # Coleta trajetórias (VISSIM ou sintéticas)
            traj_df = self.vissim.collect_trajectories()
            if traj_df is None:
                traj_df = gen.generate(n_scenarios=50)

            # Classifica cada agente com janela de trajetória
            behavior_counts = np.zeros(4, dtype=int)
            for agent in self.agents:
                pts = self._df_to_points(traj_df)
                for pt in pts:
                    agent.step(pt)
                dom = agent.dominant_behavior
                behavior_counts[dom.value] += 1
                log.debug("Agente %d → %s", agent.agent_id, dom.name)

            # Aplica parâmetros refinados no VISSIM
            params_df = self.vissim.apply_agent_params(self.agents)

            # Resumo da iteração
            total = max(sum(behavior_counts), 1)
            dist  = behavior_counts / total
            entry = {
                "iteration":       iteration,
                "behavior_dist":   dist.tolist(),
                "safe_ratio":      dist[BehaviorLabel.SAFE],
                "peril_ratio":     dist[BehaviorLabel.PERIL],
                "params_mean":     params_df.drop(columns=["agent_id","behavior"]).mean().to_dict()
                                   if not params_df.empty else {},
            }
            self.history.append(entry)
            log.info(
                "Dist. comportamental — Safe:%.2f  Cautious:%.2f  Aggressive:%.2f  Peril:%.2f",
                dist[0], dist[1], dist[2], dist[3],
            )

            # Convergência: variância da proporção de comportamento seguro
            if iteration >= 3:
                safe_series = [h["safe_ratio"] for h in self.history[-3:]]
                variance    = float(np.var(safe_series))
                if variance < self.tol:
                    log.info("Convergência atingida na iteração %d (var=%.5f).", iteration, variance)
                    break

        return self.history

    @staticmethod
    def _df_to_points(df: pd.DataFrame) -> List[TrajectoryPoint]:
        """Converte DataFrame de trajetória em lista de TrajectoryPoint."""
        pts = []
        required = {"t", "v", "gap", "accel"}
        if not required.issubset(df.columns):
            # fallback: usa colunas disponíveis com defaults
            n = min(len(df), 50)
            for i in range(n):
                pts.append(TrajectoryPoint(
                    t=float(i) * 0.1,
                    v=float(df["v"].iloc[i]) if "v" in df.columns else 15.0,
                    v_lead=12.0,
                    gap=float(df["dhw"].iloc[i]) if "dhw" in df.columns else 20.0,
                    accel=float(df["accel"].iloc[i]) if "accel" in df.columns else 0.0,
                ))
            return pts

        for _, row in df.iterrows():
            pts.append(TrajectoryPoint(
                t=row["t"], v=row["v"], v_lead=row.get("v_lead", 12.0),
                gap=row.get("gap", row.get("dhw", 20.0)),
                accel=row.get("accel", 0.0),
                lane_change=bool(row.get("lane_change", False)),
            ))
        return pts


# ---------------------------------------------------------------------------
# 8. PONTO DE ENTRADA
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("  SBA-VISSIM Driving Behavior Classifier")
    print("=" * 70)

    # 1. Gerar dados sintéticos de treinamento
    log.info("Gerando trajetórias sintéticas...")
    df_all = SyntheticTrajectoryGenerator.generate(n_scenarios=800)
    log.info("Dataset: %d amostras | distribuição:\n%s",
             len(df_all), df_all["label"].value_counts().to_string())

    # 2. Split treino / teste
    df_train, df_test = train_test_split(
        df_all, test_size=0.2, stratify=df_all["label"], random_state=42
    )

    # 3. Treinar classificador
    clf = DrivingBehaviorClassifier(model_type="gradient_boosting")
    clf.fit(df_train)

    # 4. Avaliar
    results = clf.evaluate(df_test)
    print("\n--- Relatório de Classificação ---")
    report_df = pd.DataFrame(results["classification_report"]).T
    print(report_df.round(3).to_string())
    print(f"\nCV F1-macro: {results['cv_f1_macro_mean']:.3f} ± {results['cv_f1_macro_std']:.3f}")

    print("\n--- Importância das Features ---")
    if clf.feature_importances_ is not None:
        print(clf.feature_importances_.round(4).to_string())

    # 5. Criar agentes SBA
    agents = [
        SBAAgent(agent_id=i, classifier=clf, initial_behavior=BehaviorLabel.SAFE)
        for i in range(1, 6)
    ]
    log.info("%d agentes SBA criados.", len(agents))

    # 6. Interface VISSIM (modo file — não requer instalação)
    vissim = VISSIMInterface(mode="file")

    # 7. Laço de calibração
    calib = CalibrationLoop(
        classifier=clf,
        vissim=vissim,
        agents=agents,
        max_iterations=8,
        convergence_tol=0.005,
    )
    history = calib.run()

    # 8. Resumo final
    print("\n--- Histórico de Calibração ---")
    hist_df = pd.DataFrame([
        {
            "iter":       h["iteration"],
            "safe":       round(h["safe_ratio"], 3),
            "peril":      round(h["peril_ratio"], 3),
            "W99_CC0":    round(h["params_mean"].get("W99_CC0", 0), 3),
            "W99_CC1":    round(h["params_mean"].get("W99_CC1", 0), 3),
            "v_des_ms":   round(h["params_mean"].get("DesiredSpeed_ms", 0), 2),
        }
        for h in history
    ])
    print(hist_df.to_string(index=False))

    # 9. Salvar modelo
    clf.save("sba_classifier.pkl")
    print("\nModelo salvo em: sba_classifier.pkl")
    print("Parâmetros calibrados exportados em: vissim_calibrated_params.csv")
    print("=" * 70)

    return clf, agents, history


if __name__ == "__main__":
    main()

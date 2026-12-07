import React, { useState } from "react";
import {
  EpochHistoryItem,
  FeatureImportanceItem,
  ModelMetrics,
  RocPoint,
} from "../types";

function buildPolyline(
  points: { x: number; y: number }[],
  width: number,
  height: number,
  pad: { top: number; right: number; bottom: number; left: number },
  yMin = 0,
  yMax = 1,
  xMin = 0,
  xMax = 1
): string {
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  return points
    .map((pt) => {
      const px = pad.left + ((pt.x - xMin) / Math.max(1e-9, xMax - xMin)) * innerW;
      const py = pad.top + innerH - ((pt.y - yMin) / Math.max(1e-9, yMax - yMin)) * innerH;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");
}

export const RocCurveChart: React.FC<{
  rfMetrics: ModelMetrics;
  lstmMetrics: ModelMetrics;
}> = ({ rfMetrics, lstmMetrics }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 520;
  const height = 280;
  const pad = { top: 20, right: 20, bottom: 38, left: 46 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const rfPts = rfMetrics.roc_curve.map((p: RocPoint) => ({ x: p.fpr, y: p.tpr }));
  const lstmPts = lstmMetrics.roc_curve.map((p: RocPoint) => ({ x: p.fpr, y: p.tpr }));

  const rfLine = buildPolyline(rfPts, width, height, pad);
  const lstmLine = buildPolyline(lstmPts, width, height, pad);

  const activeRf = hoverIdx !== null ? rfMetrics.roc_curve[hoverIdx] : null;
  const activeLstm =
    hoverIdx !== null
      ? lstmMetrics.roc_curve[Math.min(hoverIdx, lstmMetrics.roc_curve.length - 1)]
      : null;

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const normX = Math.min(1, Math.max(0, (relX - pad.left) / innerW));
    let bestIdx = 0;
    let bestDist = Infinity;
    rfMetrics.roc_curve.forEach((p, idx) => {
      const d = Math.abs(p.fpr - normX);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = idx;
      }
    });
    setHoverIdx(bestIdx);
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Kurva ROC (Receiver Operating Characteristic)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Random Forest AUC {rfMetrics.roc_auc.toFixed(4)} · LSTM AUC{" "}
            {lstmMetrics.roc_auc.toFixed(4)}
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-600 font-mono tabular-nums">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 bg-blue-600 inline-block" />
            Random Forest
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 border-b-2 border-dashed border-cyan-600 inline-block" />
            LSTM
          </span>
        </div>
      </div>

      <div className="relative">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto cursor-crosshair select-none"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
          role="img"
          aria-label="Grafik Kurva ROC Random Forest dan LSTM"
        >
          {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
            const y = pad.top + innerH - tick * innerH;
            const x = pad.left + tick * innerW;
            return (
              <g key={tick}>
                <line
                  x1={pad.left}
                  y1={y}
                  x2={width - pad.right}
                  y2={y}
                  stroke="#E2E8F0"
                  strokeWidth={1}
                />
                <line
                  x1={x}
                  y1={pad.top}
                  x2={x}
                  y2={height - pad.bottom}
                  stroke="#F1F5F9"
                  strokeWidth={1}
                />
                <text
                  x={pad.left - 8}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-400 text-[10px] font-mono"
                >
                  {tick.toFixed(2)}
                </text>
                <text
                  x={x}
                  y={height - pad.bottom + 14}
                  textAnchor="middle"
                  className="fill-slate-400 text-[10px] font-mono"
                >
                  {tick.toFixed(2)}
                </text>
              </g>
            );
          })}

          <line
            x1={pad.left}
            y1={height - pad.bottom}
            x2={width - pad.right}
            y2={pad.top}
            stroke="#94A3B8"
            strokeDasharray="3 4"
            strokeWidth={1}
          />

          <polyline
            fill="none"
            stroke="#2563EB"
            strokeWidth={2.2}
            points={rfLine}
          />
          <polyline
            fill="none"
            stroke="#0891B2"
            strokeWidth={2}
            strokeDasharray="6 4"
            points={lstmLine}
          />

          {activeRf && (
            <g>
              <line
                x1={pad.left + activeRf.fpr * innerW}
                y1={pad.top}
                x2={pad.left + activeRf.fpr * innerW}
                y2={height - pad.bottom}
                stroke="#64748B"
                strokeWidth={1}
                strokeDasharray="2 2"
              />
              <circle
                cx={pad.left + activeRf.fpr * innerW}
                cy={pad.top + innerH - activeRf.tpr * innerH}
                r={4}
                fill="#2563EB"
                stroke="#FFFFFF"
                strokeWidth={1.5}
              />
            </g>
          )}

          {activeLstm && (
            <circle
              cx={pad.left + activeLstm.fpr * innerW}
              cy={pad.top + innerH - activeLstm.tpr * innerH}
              r={4}
              fill="#0891B2"
              stroke="#FFFFFF"
              strokeWidth={1.5}
            />
          )}

          <text
            x={pad.left + innerW / 2}
            y={height - 6}
            textAnchor="middle"
            className="fill-slate-500 text-[11px]"
          >
            False Positive Rate (1 - Spesifisitas)
          </text>
          <text
            x={14}
            y={pad.top + innerH / 2}
            textAnchor="middle"
            transform={`rotate(-90 14 ${pad.top + innerH / 2})`}
            className="fill-slate-500 text-[11px]"
          >
            True Positive Rate (Sensitivitas)
          </text>
        </svg>

        <div className="mt-2 h-5 text-xs font-mono tabular-nums text-slate-600 flex items-center justify-between border-t border-slate-100 pt-2">
          {activeRf && activeLstm ? (
            <>
              <span>
                RF: FPR {activeRf.fpr.toFixed(3)} / TPR {activeRf.tpr.toFixed(3)}
              </span>
              <span>
                LSTM: FPR {activeLstm.fpr.toFixed(3)} / TPR {activeLstm.tpr.toFixed(3)}
              </span>
            </>
          ) : (
            <span className="text-slate-400">
              Arahkan kursor ke grafik untuk memeriksa koordinat kurva ROC
            </span>
          )}
        </div>
      </div>
    </div>
  );
};

export const LstmEpochChart: React.FC<{ history: EpochHistoryItem[] }> = ({
  history,
}) => {
  const [mode, setMode] = useState<"loss" | "acc">("loss");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (!history.length) return null;

  const width = 520;
  const height = 280;
  const pad = { top: 20, right: 20, bottom: 38, left: 46 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const maxEpoch = history[history.length - 1].epoch;
  const minEpoch = history[0].epoch;

  const yValues = history.flatMap((h) =>
    mode === "loss" ? [h.train_loss, h.val_loss] : [h.train_acc, h.val_acc]
  );
  const rawMax = Math.max(...yValues);
  const rawMin = Math.min(...yValues);
  const yMin = mode === "acc" ? Math.max(0.4, Math.floor(rawMin * 10) / 10 - 0.05) : 0;
  const yMax = mode === "acc" ? 1.0 : Math.ceil(rawMax * 10) / 10 + 0.05;

  const trainPts = history.map((h) => ({
    x: h.epoch,
    y: mode === "loss" ? h.train_loss : h.train_acc,
  }));
  const valPts = history.map((h) => ({
    x: h.epoch,
    y: mode === "loss" ? h.val_loss : h.val_acc,
  }));

  const trainLine = buildPolyline(trainPts, width, height, pad, yMin, yMax, minEpoch, maxEpoch);
  const valLine = buildPolyline(valPts, width, height, pad, yMin, yMax, minEpoch, maxEpoch);

  const active = hoverIdx !== null ? history[hoverIdx] : history[history.length - 1];

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const normX = Math.min(1, Math.max(0, (relX - pad.left) / innerW));
    const idx = Math.min(
      history.length - 1,
      Math.max(0, Math.round(normX * (history.length - 1)))
    );
    setHoverIdx(idx);
  };

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => yMin + f * (yMax - yMin));

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Kurva Pelatihan LSTM per Epoch
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            {history.length} epoch · Adam BPTT · 4-step clinical sequence
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
          <button
            type="button"
            onClick={() => setMode("loss")}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              mode === "loss"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Binary Loss
          </button>
          <button
            type="button"
            onClick={() => setMode("acc")}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              mode === "acc"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Akurasi
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto cursor-crosshair select-none"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
        role="img"
        aria-label="Grafik Riwayat Training LSTM"
      >
        {yTicks.map((val, idx) => {
          const y = pad.top + innerH - ((val - yMin) / Math.max(1e-9, yMax - yMin)) * innerH;
          return (
            <g key={idx}>
              <line
                x1={pad.left}
                y1={y}
                x2={width - pad.right}
                y2={y}
                stroke="#E2E8F0"
                strokeWidth={1}
              />
              <text
                x={pad.left - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
          const ep = Math.round(minEpoch + frac * (maxEpoch - minEpoch));
          const x = pad.left + frac * innerW;
          return (
            <text
              key={idx}
              x={x}
              y={height - pad.bottom + 14}
              textAnchor="middle"
              className="fill-slate-400 text-[10px] font-mono"
            >
              {ep}
            </text>
          );
        })}

        <polyline fill="none" stroke="#0891B2" strokeWidth={2.2} points={trainLine} />
        <polyline
          fill="none"
          stroke="#F59E0B"
          strokeWidth={2}
          strokeDasharray="5 4"
          points={valLine}
        />

        {active && (
          <g>
            <line
              x1={
                pad.left +
                ((active.epoch - minEpoch) / Math.max(1, maxEpoch - minEpoch)) * innerW
              }
              y1={pad.top}
              x2={
                pad.left +
                ((active.epoch - minEpoch) / Math.max(1, maxEpoch - minEpoch)) * innerW
              }
              y2={height - pad.bottom}
              stroke="#64748B"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
            <circle
              cx={
                pad.left +
                ((active.epoch - minEpoch) / Math.max(1, maxEpoch - minEpoch)) * innerW
              }
              cy={
                pad.top +
                innerH -
                (((mode === "loss" ? active.train_loss : active.train_acc) - yMin) /
                  Math.max(1e-9, yMax - yMin)) *
                  innerH
              }
              r={4}
              fill="#0891B2"
              stroke="#FFFFFF"
              strokeWidth={1.5}
            />
            <circle
              cx={
                pad.left +
                ((active.epoch - minEpoch) / Math.max(1, maxEpoch - minEpoch)) * innerW
              }
              cy={
                pad.top +
                innerH -
                (((mode === "loss" ? active.val_loss : active.val_acc) - yMin) /
                  Math.max(1e-9, yMax - yMin)) *
                  innerH
              }
              r={4}
              fill="#F59E0B"
              stroke="#FFFFFF"
              strokeWidth={1.5}
            />
          </g>
        )}

        <text
          x={pad.left + innerW / 2}
          y={height - 6}
          textAnchor="middle"
          className="fill-slate-500 text-[11px]"
        >
          Epoch Pelatihan
        </text>
      </svg>

      <div className="mt-2 h-5 text-xs font-mono tabular-nums text-slate-600 flex items-center justify-between border-t border-slate-100 pt-2">
        <span>Epoch {active.epoch}</span>
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-cyan-600 inline-block" />
            Train: {mode === "loss" ? active.train_loss.toFixed(4) : `${(active.train_acc * 100).toFixed(1)}%`}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-amber-500 inline-block" />
            Validasi: {mode === "loss" ? active.val_loss.toFixed(4) : `${(active.val_acc * 100).toFixed(1)}%`}
          </span>
        </div>
      </div>
    </div>
  );
};

export const FeatureImportanceChart: React.FC<{
  items: FeatureImportanceItem[];
}> = ({ items }) => {
  const top = items.slice(0, 10);
  const maxVal = Math.max(...top.map((i) => i.importance), 0.01);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="mb-4">
        <h3 className="text-sm font-semibold text-slate-900">
          Kontribusi Fitur Random Forest (Gini Importance)
        </h3>
        <p className="text-xs text-slate-500 mt-0.5">
          10 fitur klinis dengan bobot pemisahan terbesar pada seluruh pohon keputusan
        </p>
      </div>
      <div className="space-y-2.5">
        {top.map((item) => {
          const pct = (item.importance / maxVal) * 100;
          return (
            <div key={item.feature} className="grid grid-cols-12 items-center gap-3 text-xs">
              <div className="col-span-4 font-mono text-slate-700 truncate" title={item.feature}>
                {item.feature}
              </div>
              <div className="col-span-6 h-2.5 bg-slate-100 rounded-sm overflow-hidden">
                <div
                  className="h-full bg-blue-600 rounded-sm"
                  style={{ width: `${pct.toFixed(1)}%` }}
                />
              </div>
              <div className="col-span-2 text-right font-mono tabular-nums text-slate-700">
                {(item.importance * 100).toFixed(2)}%
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export const ConfusionMatrixCard: React.FC<{
  title: string;
  subtitle: string;
  matrix: [[number, number], [number, number]];
  accent: "blue" | "cyan";
}> = ({ title, subtitle, matrix, accent }) => {
  const [[tn, fp], [fn, tp]] = matrix;
  const total = tn + fp + fn + tp;
  const accentBg = accent === "blue" ? "bg-blue-50 border-blue-200 text-blue-900" : "bg-cyan-50 border-cyan-200 text-cyan-900";

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="mb-4">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <p className="text-xs text-slate-500 mt-0.5">
          {subtitle} · Total uji {total} pasien
        </p>
      </div>
      <div className="grid grid-cols-3 gap-2 text-xs">
        <div />
        <div className="text-center font-medium text-slate-500 pb-1">Prediksi: Sehat (0)</div>
        <div className="text-center font-medium text-slate-500 pb-1">Prediksi: Risiko (1)</div>

        <div className="flex items-center font-medium text-slate-500 pr-2">
          Aktual: Sehat (0)
        </div>
        <div className={`border rounded-md p-3 text-center ${accentBg}`}>
          <div className="text-xl font-mono font-semibold tabular-nums">{tn}</div>
          <div className="text-[11px] opacity-80 mt-0.5">True Negative</div>
        </div>
        <div className="border border-slate-200 bg-slate-50 rounded-md p-3 text-center text-slate-700">
          <div className="text-xl font-mono font-semibold tabular-nums">{fp}</div>
          <div className="text-[11px] text-slate-500 mt-0.5">False Positive</div>
        </div>

        <div className="flex items-center font-medium text-slate-500 pr-2">
          Aktual: Risiko (1)
        </div>
        <div className="border border-slate-200 bg-slate-50 rounded-md p-3 text-center text-slate-700">
          <div className="text-xl font-mono font-semibold tabular-nums">{fn}</div>
          <div className="text-[11px] text-slate-500 mt-0.5">False Negative</div>
        </div>
        <div className={`border rounded-md p-3 text-center ${accentBg}`}>
          <div className="text-xl font-mono font-semibold tabular-nums">{tp}</div>
          <div className="text-[11px] opacity-80 mt-0.5">True Positive</div>
        </div>
      </div>
    </div>
  );
};

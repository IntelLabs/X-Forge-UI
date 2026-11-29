import dagre from "@dagrejs/dagre";
import { Background, Handle, Position, ReactFlow, type Edge, type Node, type NodeProps } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import clsx from "clsx";
import { useMemo } from "react";
import type { KernelTree, Trial } from "../lib/api";
import { OUTCOME_COLOR, fmtSpeedup, fmtUs } from "../lib/format";

const W = 132;
const H = 58;

type TrialNodeData = { trial: Trial | null; best: boolean; selected: boolean; baselineUs: number | null };

function TrialNode({ data }: NodeProps<Node<TrialNodeData>>) {
  const t = data.trial;
  const color = t ? OUTCOME_COLOR[t.outcome] : "#52525b";
  return (
    <div
      title={t?.strategy || "baseline"}
      className={clsx(
        "rounded-md bg-white px-2 py-1.5 text-xs shadow-sm ring-1 transition-shadow",
        data.selected ? "ring-2 ring-indigo-500" : "ring-zinc-300",
        data.best && "shadow-md shadow-emerald-200",
      )}
      style={{ width: W, borderLeft: `4px solid ${color}` }}
    >
      <Handle type="target" position={Position.Top} className="!h-1 !w-1 !border-0 !bg-zinc-300" />
      <div className="flex items-center justify-between">
        <span className="font-semibold text-zinc-800">{t ? t.id : "baseline"}</span>
        {data.best && <span className="rounded bg-emerald-100 px-1 text-[10px] font-semibold text-emerald-700">best</span>}
      </div>
      {t ? (
        <div className="mt-0.5 flex items-center justify-between font-mono">
          <span style={{ color }}>{t.outcome === "incorrect" || t.outcome === "failed" ? t.outcome : fmtSpeedup(t.speedup)}</span>
          <span className="text-zinc-400">{fmtUs(t.time_us)}</span>
        </div>
      ) : (
        <div className="mt-0.5 font-mono text-zinc-500">{fmtUs(data.baselineUs)}</div>
      )}
      <Handle type="source" position={Position.Bottom} className="!h-1 !w-1 !border-0 !bg-zinc-300" />
    </div>
  );
}

const nodeTypes = { trial: TrialNode };
const ROOT = "__baseline__";

/** The trial tree from `parent` links, laid out top-down; the baseline is the root. */
export function TrialTree({ tree, selected, onSelect }: { tree: KernelTree; selected: string | null; onSelect: (id: string | null) => void }) {
  const { nodes, edges } = useMemo(() => {
    const g = new dagre.graphlib.Graph();
    g.setGraph({ rankdir: "TB", nodesep: 18, ranksep: 36 });
    g.setDefaultEdgeLabel(() => ({}));
    g.setNode(ROOT, { width: W, height: H });
    const ids = new Set(tree.trials.map((t) => t.id));
    for (const t of tree.trials) g.setNode(t.id, { width: W, height: H });
    const edges: Edge[] = [];
    for (const t of tree.trials) {
      const parent = t.parent && ids.has(t.parent) ? t.parent : ROOT;
      g.setEdge(parent, t.id);
      edges.push({
        id: `${parent}-${t.id}`,
        source: parent,
        target: t.id,
        style: { stroke: "#d4d4d8" },
      });
    }
    dagre.layout(g);
    const mk = (id: string, trial: Trial | null): Node<TrialNodeData> => {
      const p = g.node(id);
      return {
        id,
        type: "trial",
        position: { x: p.x - W / 2, y: p.y - H / 2 },
        data: { trial, best: id === tree.best_trial, selected: (selected ?? ROOT) === id, baselineUs: tree.baseline_us },
        draggable: false,
      };
    };
    const nodes = [mk(ROOT, null), ...tree.trials.map((t) => mk(t.id, t))];
    return { nodes, edges };
  }, [tree, selected]);

  const height = Math.min(560, Math.max(220, (Math.max(...nodes.map((n) => n.position.y)) + H + 40)));
  return (
    <div style={{ height }} className="rounded-md bg-zinc-50">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.15, maxZoom: 1 }}
        nodesConnectable={false}
        proOptions={{ hideAttribution: true }}
        onNodeClick={(_, n) => onSelect(n.id === ROOT ? null : n.id)}
        minZoom={0.3}
      >
        <Background gap={16} color="#e4e4e7" />
      </ReactFlow>
    </div>
  );
}

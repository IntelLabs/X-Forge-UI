import Editor, { DiffEditor, loader } from "@monaco-editor/react";
import * as monaco from "monaco-editor";
import EditorWorker from "monaco-editor/editor/editor.worker?worker";
import JsonWorker from "monaco-editor/language/json/json.worker?worker";

// Bundle Monaco instead of fetching it from a CDN: the UI runs on hosts without internet.
// JSON has its own language worker (outline, folding, hover); every other language here
// (Python, C++, YAML, shell, Markdown) is served by the generic editor worker.
self.MonacoEnvironment = {
  getWorker: (_id: string, label: string) => (label === "json" ? new JsonWorker() : new EditorWorker()),
};
loader.config({ monaco });

const OPTIONS = {
  minimap: { enabled: false },
  fontSize: 12.5,
  scrollBeyondLastLine: false,
  automaticLayout: true,
  tabSize: 4,
  renderWhitespace: "selection" as const,
};

export function CodeEditor({
  value,
  onChange,
  language,
  height = 420,
  readOnly,
}: {
  value: string;
  onChange?: (v: string) => void;
  language: string;
  height?: number | string;
  readOnly?: boolean;
}) {
  return (
    <div className="overflow-hidden rounded-md ring-1 ring-zinc-200">
      <Editor
        height={height}
        language={language}
        value={value}
        onChange={(v) => onChange?.(v ?? "")}
        options={{ ...OPTIONS, readOnly: readOnly || !onChange }}
      />
    </div>
  );
}

export function CodeDiff({
  original,
  modified,
  language,
  height = 520,
}: {
  original: string;
  modified: string;
  language: string;
  height?: number | string;
}) {
  return (
    <div className="overflow-hidden rounded-md ring-1 ring-zinc-200">
      <DiffEditor
        height={height}
        language={language}
        original={original}
        modified={modified}
        options={{ ...OPTIONS, readOnly: true, renderSideBySide: true }}
      />
    </div>
  );
}

import {
  App,
  ItemView,
  Plugin,
  PluginSettingTab,
  Setting,
  WorkspaceLeaf,
  TFile,
} from "obsidian";

// ── Constants ─────────────────────────────────────────────────────────────────

const VIEW_TYPE = "vault-rag";
const DEFAULT_SERVER = "http://127.0.0.1:8000";

// ── Settings ──────────────────────────────────────────────────────────────────

interface RagSettings {
  serverUrl: string;
  topK: number;
}

const DEFAULT_SETTINGS: RagSettings = {
  serverUrl: DEFAULT_SERVER,
  topK: 5,
};

// ── Types ─────────────────────────────────────────────────────────────────────

interface SourceChunk {
  source: string;
  chunk: number;
  text: string;
  distance: number;
}

interface QueryResponse {
  answer: string;
  sources: SourceChunk[];
}

// ── Side Panel View ───────────────────────────────────────────────────────────

class RagView extends ItemView {
  private settings: RagSettings;

  constructor(leaf: WorkspaceLeaf, settings: RagSettings) {
    super(leaf);
    this.settings = settings;
  }

  getViewType() {
    return VIEW_TYPE;
  }

  getDisplayText() {
    return "Vault RAG";
  }

  getIcon() {
    return "search";
  }

  async onOpen() {
    this.render();
  }

  updateSettings(settings: RagSettings) {
    this.settings = settings;
  }

  private render() {
    const root = this.containerEl.children[1] as HTMLElement;
    root.empty();
    root.addClass("rag-container");

    // Input row
    const inputRow = root.createDiv({ cls: "rag-input-row" });

    const textarea = inputRow.createEl("textarea", {
      cls: "rag-input",
      attr: { placeholder: "Ask your vault anything…", rows: "3" },
    });

    const btn = inputRow.createEl("button", {
      cls: "rag-submit-btn",
      text: "Ask",
    });

    // Results area
    const results = root.createDiv({ cls: "rag-results" });
    const status = results.createDiv({ cls: "rag-status", text: "Ready." });

    // Submit on button click or Ctrl/Cmd+Enter
    const submit = async () => {
      const query = textarea.value.trim();
      if (!query) return;

      btn.disabled = true;
      btn.textContent = "…";
      status.textContent = "Querying…";
      results.empty();
      results.appendChild(status);

      try {
        const data = await this.query(query);
        this.renderResults(results, data);
      } catch (err) {
        results.empty();
        results.createDiv({
          cls: "rag-error",
          text: `Error: ${err instanceof Error ? err.message : String(err)}`,
        });
      } finally {
        btn.disabled = false;
        btn.textContent = "Ask";
      }
    };

    btn.addEventListener("click", submit);
    textarea.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        submit();
      }
    });
  }

  private async query(query: string): Promise<QueryResponse> {
    const res = await fetch(`${this.settings.serverUrl}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: this.settings.topK }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail ?? res.statusText);
    }

    return res.json();
  }

  private renderResults(container: HTMLElement, data: QueryResponse) {
    container.empty();

    // Answer block
    container.createDiv({ cls: "rag-answer", text: data.answer });

    // Sources
    if (data.sources.length > 0) {
      container.createDiv({ cls: "rag-sources-label", text: "Sources" });
      const sourcesList = container.createDiv({ cls: "rag-sources" });

      // Deduplicate by source file
      const seen = new Set<string>();
      for (const s of data.sources) {
        if (seen.has(s.source)) continue;
        seen.add(s.source);

        const link = sourcesList.createEl("a", {
          cls: "rag-source-link",
          text: s.source.replace(/\.md$/, ""),
          attr: { title: s.source },
        });

        link.addEventListener("click", async (e) => {
          e.preventDefault();
          const file = this.app.vault.getAbstractFileByPath(s.source);
          if (file instanceof TFile) {
            const leaf = this.app.workspace.getLeaf(false);
            await leaf.openFile(file);
          }
        });
      }
    }
  }
}

// ── Settings Tab ──────────────────────────────────────────────────────────────

class RagSettingTab extends PluginSettingTab {
  plugin: RagPlugin;

  constructor(app: App, plugin: RagPlugin) {
    super(app, plugin);
    this.plugin = plugin;
  }

  display() {
    const { containerEl } = this;
    containerEl.empty();

    new Setting(containerEl)
      .setName("Server URL")
      .setDesc("URL of your running FastAPI RAG server.")
      .addText((text) =>
        text
          .setPlaceholder(DEFAULT_SERVER)
          .setValue(this.plugin.settings.serverUrl)
          .onChange(async (value) => {
            this.plugin.settings.serverUrl = value || DEFAULT_SERVER;
            await this.plugin.saveSettings();
          })
      );

    new Setting(containerEl)
      .setName("Results to retrieve")
      .setDesc("Number of note chunks to pass to Claude (1–10).")
      .addSlider((slider) =>
        slider
          .setLimits(1, 10, 1)
          .setValue(this.plugin.settings.topK)
          .setDynamicTooltip()
          .onChange(async (value) => {
            this.plugin.settings.topK = value;
            await this.plugin.saveSettings();
          })
      );
  }
}

// ── Plugin ────────────────────────────────────────────────────────────────────

export default class RagPlugin extends Plugin {
  settings: RagSettings;

  async onload() {
    await this.loadSettings();

    this.registerView(VIEW_TYPE, (leaf) => new RagView(leaf, this.settings));

    this.addRibbonIcon("search", "Vault RAG", () => this.activateView());

    this.addCommand({
      id: "open-vault-rag",
      name: "Open Vault RAG panel",
      callback: () => this.activateView(),
    });

    this.addSettingTab(new RagSettingTab(this.app, this));
  }

  async onunload() {
    this.app.workspace.detachLeavesOfType(VIEW_TYPE);
  }

  async activateView() {
    const { workspace } = this.app;
    let leaf = workspace.getLeavesOfType(VIEW_TYPE)[0];

    if (!leaf) {
      leaf = workspace.getRightLeaf(false)!;
      await leaf.setViewState({ type: VIEW_TYPE, active: true });
    }

    workspace.revealLeaf(leaf);
  }

  async loadSettings() {
    this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
  }

  async saveSettings() {
    await this.saveData(this.settings);
    // Push updated settings to any open view
    this.app.workspace.getLeavesOfType(VIEW_TYPE).forEach((leaf) => {
      if (leaf.view instanceof RagView) {
        leaf.view.updateSettings(this.settings);
      }
    });
  }
}

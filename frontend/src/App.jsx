
import { useEffect, useRef, useState } from "react";
import {
  Atom, Activity, ArrowRight, ArrowDownToLine, BarChart3,
  BatteryCharging, CheckCircle2, CircleHelp, Cpu, Database,
  FileSpreadsheet, FlaskConical, LayoutDashboard, LoaderCircle,
  Menu, Moon, Sun, Upload, Zap, X, AlertCircle, ChevronDown
} from "lucide-react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip
} from "recharts";
import "./App.css";

const API = "http://127.0.0.1:5000/api";

function App() {
  const [theme, setTheme] = useState(
    () => localStorage.getItem("voltage-theme") || "dark"
  );
  const [page, setPage] = useState("Overview");
  const [menuOpen, setMenuOpen] = useState(false);
  const [formula, setFormula] = useState("");
  const [ion, setIon] = useState("Li");
  const [prediction, setPrediction] = useState(null);
  const [file, setFile] = useState(null);
  const [bulk, setBulk] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const fileRef = useRef(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("voltage-theme", theme);
  }, [theme]);

  useEffect(() => {
    fetch(`${API}/metrics`)
      .then(response => {
        if (!response.ok) throw new Error("Metrics unavailable");
        return response.json();
      })
      .then(setMetrics)
      .catch(() => setMetrics(null));
  }, []);

  const hasMetrics = Boolean(
    metrics &&
    (metrics.mae != null || metrics.r2 != null ||
      metrics.within_05 != null)
  );

  const navItems = [
    { name: "Overview", icon: LayoutDashboard },
    { name: "Predict Voltage", icon: Zap },
    { name: "Batch Prediction", icon: FileSpreadsheet },
    { name: "Model Insights", icon: BarChart3 }
  ];

  const chartData = [
    { name: "±0.5 V", value: Number(metrics?.within_05 ?? 0) },
    { name: "±1.0 V", value: Number(metrics?.within_10 ?? 0) },
    { name: "±1.5 V", value: Number(metrics?.within_15 ?? 0) }
  ];

  async function predictOne(event) {
    event.preventDefault();
    setError("");
    setPrediction(null);
    setLoading(true);

    try {
      const response = await fetch(`${API}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          formula: formula.trim(),
          working_ion: ion
        })
      });

      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Prediction failed.");
      setPrediction(data);
    } catch (err) {
      setError(err.message || "Could not connect to Flask.");
    } finally {
      setLoading(false);
    }
  }

  async function predictCSV(event) {
    event.preventDefault();
    setError("");
    setBulk(null);

    if (!file) {
      setError("Please select a CSV file.");
      return;
    }

    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API}/predict-csv`, {
        method: "POST",
        body: formData
      });

      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "CSV prediction failed.");
      setBulk(data);
    } catch (err) {
      setError(err.message || "Could not connect to Flask.");
    } finally {
      setLoading(false);
    }
  }

  function downloadCSV() {
    if (!bulk?.csv) return;

    const blob = new Blob([bulk.csv], {
      type: "text/csv;charset=utf-8;"
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "voltage_predictions.csv";
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
        <a className="brand" href="#" onClick={e => {
          e.preventDefault();
          setPage("Overview");
        }}>
          <span className="brand-icon"><Atom size={26} /></span>
          <span className="brand-name">
            Volt<span>AI</span>
            <small>BATTERY INTELLIGENCE</small>
          </span>
        </a>

        <div className="side-label">WORKSPACE</div>

        <nav className="nav-list">
          {navItems.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-link ${page === name ? "active" : ""}`}
              onClick={() => {
                setPage(name);
                setMenuOpen(false);
                setError("");
              }}
            >
              <Icon size={18} />
              <span>{name}</span>
              {page === name && <span className="nav-dot" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="status-card">
            <span className={`status-orb ${metrics ? "" : "offline"}`} />
            <div>
              <strong>ML Workspace</strong>
              <small>{metrics ? "API reachable" : "Checking API status"}</small>
            </div>
          </div>
          <div className="sidebar-foot">
            <BatteryCharging size={15} />
            MATERIALS × MACHINE LEARNING
          </div>
        </div>
      </aside>

      {menuOpen && (
        <button
          className="mobile-scrim"
          onClick={() => setMenuOpen(false)}
          aria-label="Close navigation"
        />
      )}

      <main className="main-area">
        <header className="topbar">
          <button
            className="icon-button mobile-menu-button"
            onClick={() => setMenuOpen(!menuOpen)}
            aria-label="Toggle navigation"
          >
            {menuOpen ? <X size={19} /> : <Menu size={19} />}
          </button>

          <div className="breadcrumbs">
            Workspace <span>/</span> <strong>{page}</strong>
          </div>

          <div className="top-actions">
            <span className="environment">
              <span /> RESEARCH ENVIRONMENT
            </span>
            <button
              className="icon-button"
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
              title="Toggle theme"
              aria-label="Toggle dark and light theme"
            >
              {theme === "dark" ? <Sun size={19} /> : <Moon size={19} />}
            </button>
            <div className="avatar">VA</div>
          </div>
        </header>

        <div className="page-content">
          {error && (
            <div className="alert error-alert" role="alert">
              <AlertCircle size={18} />
              <span>{error}</span>
              <button onClick={() => setError("")} aria-label="Dismiss error">
                <X size={16} />
              </button>
            </div>
          )}

          {page === "Overview" && (
            <>
              <section className="hero">
                <div className="hero-content">
                  <div className="eyebrow">
                    <span className="eyebrow-line" />
                    MATERIALS SCIENCE · AI LAB
                  </div>
                  <h1>Predict the next<br />generation of <span>batteries.</span></h1>
                  <p>
                    Machine learning for electrode material voltage prediction.
                    Explore materials, estimate voltage, and turn scientific
                    data into insight.
                  </p>
                  <div className="hero-actions">
                    <button className="primary-button" onClick={() => setPage("Predict Voltage")}>
                      Start predicting <ArrowRight size={17} />
                    </button>
                    <button className="secondary-button" onClick={() => setPage("Model Insights")}>
                      Explore model <BarChart3 size={17} />
                    </button>
                  </div>
                  <div className="hero-trust">
                    <CheckCircle2 size={15} /> Research-focused
                    <span /> Data-driven predictions
                  </div>
                </div>

                <div className="hero-art" aria-hidden="true">
                  <div className="orbit orbit-one" />
                  <div className="orbit orbit-two" />
                  <div className="orbit orbit-three" />
                  <div className="atom-core"><Atom size={76} /></div>
                  <div className="floating-chip chip-one"><Zap size={15} /> VOLTAGE</div>
                  <div className="floating-chip chip-two"><Activity size={15} /> ML MODEL</div>
                  <div className="art-caption">MATERIAL INTELLIGENCE <span>01 / 04</span></div>
                </div>
              </section>

              <div className="section-heading">
                <div>
                  <div className="eyebrow">YOUR WORKSPACE</div>
                  <h2>Project overview</h2>
                </div>
                <span className="live-label"><span /> VERIFIED DATA ONLY</span>
              </div>

              <section className="stats-grid">
                <StatCard icon={Database} label="Dataset records"
                  value={metrics?.dataset_records != null
                    ? Number(metrics.dataset_records).toLocaleString() : "—"}
                  note="Configured dataset" />
                <StatCard icon={Cpu} label="Active model"
                  value={metrics?.model_name || "Not configured"}
                  note="Backend model status" />
                <StatCard icon={Activity} label="Mean absolute error"
                  value={metrics?.mae != null ? `${Number(metrics.mae).toFixed(3)} V` : "—"}
                  note="Evaluation result" />
                <StatCard icon={BarChart3} label="Model R²"
                  value={metrics?.r2 != null ? Number(metrics.r2).toFixed(3) : "—"}
                  note="Evaluation result" />
              </section>

              <section className="content-grid">
                <div className="panel">
                  <div className="panel-heading">
                    <div><h3>Prediction tolerance</h3><p>Verified evaluation metrics</p></div>
                    <BarChart3 size={20} />
                  </div>
                  {hasMetrics ? (
                    <ToleranceChart data={chartData} />
                  ) : (
                    <EmptyState icon={BarChart3} title="Metrics not configured"
                      text="Connect your trained model and verified evaluation results." />
                  )}
                </div>

                <div className="panel quick-panel">
                  <div className="panel-heading">
                    <div><h3>Quick actions</h3><p>Choose your workflow</p></div>
                    <Zap size={20} />
                  </div>
                  <QuickAction icon={Zap} title="Predict one material"
                    desc="Run a single prediction" onClick={() => setPage("Predict Voltage")} />
                  <QuickAction icon={FileSpreadsheet} title="Batch prediction"
                    desc="Predict from CSV features" onClick={() => setPage("Batch Prediction")} />
                  <QuickAction icon={FlaskConical} title="Model insights"
                    desc="Review model metrics" onClick={() => setPage("Model Insights")} />
                </div>
              </section>
            </>
          )}

          {page === "Predict Voltage" && (
            <>
              <PageTitle eyebrow="SINGLE MATERIAL ANALYSIS"
                title="Voltage prediction"
                desc="Enter a material formula to request a prediction from your Python model." />

              <section className="prediction-layout">
                <div className="panel">
                  <div className="panel-heading">
                    <div><h3>Material details</h3><p>Enter the material information.</p></div>
                    <Atom size={22} />
                  </div>

                  <form className="form-stack" onSubmit={predictOne}>
                    <label>
                      Material formula <span className="required">*</span>
                      <input
                        value={formula}
                        onChange={e => setFormula(e.target.value)}
                        placeholder="e.g. LiFePO4"
                        required
                      />
                      <small>Use a chemical formula represented by your dataset.</small>
                    </label>

                    <label>
                      Working ion <span className="required">*</span>
                      <span className="select-wrap">
                        <select value={ion} onChange={e => setIon(e.target.value)}>
                          <option value="Li">Lithium (Li)</option>
                          <option value="Na">Sodium (Na)</option>
                          <option value="K">Potassium (K)</option>
                          <option value="Mg">Magnesium (Mg)</option>
                          <option value="Ca">Calcium (Ca)</option>
                          <option value="Zn">Zinc (Zn)</option>
                          <option value="Al">Aluminium (Al)</option>
                          <option value="Y">Yttrium (Y)</option>
                        </select>
                        <ChevronDown size={16} />
                      </span>
                    </label>

                    <div className="info-note">
                      <CircleHelp size={17} />
                      <span>A formula-only prediction requires a compatible feature-generation pipeline. The backend will explain if one is not configured.</span>
                    </div>

                    <button className="primary-button full-button" disabled={loading}>
                      {loading
                        ? <><LoaderCircle className="spin" size={18} /> Predicting...</>
                        : <>Predict voltage <ArrowRight size={17} /></>}
                    </button>
                  </form>
                </div>

                <div className="panel result-panel">
                  <div className="panel-heading">
                    <div><h3>Prediction result</h3><p>Result from the connected model</p></div>
                    <Activity size={21} />
                  </div>

                  {prediction ? (
                    <div className="result-value">
                      <span className="result-badge"><CheckCircle2 size={15} /> PREDICTION COMPLETE</span>
                      <div className="voltage-number">
                        {Number(prediction.predicted_voltage_V).toFixed(3)}<span>V</span>
                      </div>
                      <p>Estimated average voltage</p>
                      <div className="result-meta">
                        <span>Material</span><strong>{prediction.formula || formula}</strong>
                        <span>Working ion</span><strong>{prediction.working_ion || ion}</strong>
                      </div>
                    </div>
                  ) : (
                    <EmptyState icon={BatteryCharging} title="Waiting for a material"
                      text="Submit the form to request a real prediction from the Python model." />
                  )}
                </div>
              </section>
            </>
          )}

          {page === "Batch Prediction" && (
            <>
              <PageTitle eyebrow="HIGH-THROUGHPUT SCREENING"
                title="Batch prediction"
                desc="Upload a CSV with the exact feature columns required by your trained model." />

              <section className="panel upload-panel">
                <div className="panel-heading">
                  <div><h3>Upload dataset</h3><p>CSV files only · Maximum 16 MB</p></div>
                  <FileSpreadsheet size={22} />
                </div>

                <form onSubmit={predictCSV}>
                  <button
                    type="button"
                    className={`drop-zone ${file ? "file-selected" : ""}`}
                    onClick={() => fileRef.current?.click()}
                    onDragOver={e => e.preventDefault()}
                    onDrop={e => {
                      e.preventDefault();
                      const selected = e.dataTransfer.files?.[0];
                      if (selected) {
                        setFile(selected);
                        setBulk(null);
                      }
                    }}
                  >
                    <span className="upload-icon"><Upload size={25} /></span>
                    <strong>{file ? file.name : "Drop your CSV file here"}</strong>
                    <span>{file ? `${(file.size / 1024).toFixed(1)} KB · Selected` : "or click to browse files"}</span>
                    <span className="browse-label">Choose CSV file</span>
                  </button>

                  <input
                    ref={fileRef}
                    type="file"
                    accept=".csv,text/csv"
                    hidden
                    onChange={e => {
                      setFile(e.target.files?.[0] || null);
                      setBulk(null);
                    }}
                  />

                  <div className="upload-bottom">
                    <div className="info-note">
                      <CircleHelp size={17} />
                      <span>Upload numeric feature columns required by your model. A formula-only file may not be sufficient.</span>
                    </div>
                    <button className="primary-button" type="submit" disabled={loading || !file}>
                      {loading
                        ? <><LoaderCircle className="spin" size={18} /> Processing...</>
                        : <>Run batch prediction <ArrowRight size={17} /></>}
                    </button>
                  </div>
                </form>
              </section>

              {bulk && (
                <section className="panel bulk-results">
                  <div className="panel-heading">
                    <div><h3>Batch results</h3><p>{bulk.row_count} rows processed</p></div>
                    <button className="secondary-button" onClick={downloadCSV}>
                      <ArrowDownToLine size={16} /> Download CSV
                    </button>
                  </div>
                  <div className="table-scroll">
                    <table>
                      <thead><tr>{bulk.columns.map(c => <th key={c}>{c}</th>)}</tr></thead>
                      <tbody>
                        {bulk.preview.map((row, i) => (
                          <tr key={i}>
                            {bulk.columns.map(c => <td key={c}>{String(row[c] ?? "")}</td>)}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </>
          )}

          {page === "Model Insights" && (
            <>
              <PageTitle eyebrow="MODEL EVALUATION"
                title="Model insights"
                desc="Review verified evaluation results from your configured model." />

              <section className="stats-grid">
                <StatCard icon={Activity} label="MAE"
                  value={metrics?.mae != null ? `${Number(metrics.mae).toFixed(4)} V` : "—"}
                  note="Mean absolute error" />
                <StatCard icon={BarChart3} label="RMSE"
                  value={metrics?.rmse != null ? `${Number(metrics.rmse).toFixed(4)} V` : "—"}
                  note="Root mean squared error" />
                <StatCard icon={Cpu} label="R² score"
                  value={metrics?.r2 != null ? Number(metrics.r2).toFixed(4) : "—"}
                  note="Coefficient of determination" />
                <StatCard icon={Database} label="Test samples"
                  value={metrics?.test_samples != null ? Number(metrics.test_samples).toLocaleString() : "—"}
                  note="Evaluated test set" />
              </section>

              <section className="panel insights-chart">
                <div className="panel-heading">
                  <div><h3>Prediction tolerance</h3><p>Percentage within each absolute voltage error threshold.</p></div>
                  <Activity size={20} />
                </div>
                {hasMetrics ? (
                  <ToleranceChart data={chartData} />
                ) : (
                  <EmptyState icon={BarChart3} title="No verified metrics loaded"
                    text="Configure the backend with results from your actual held-out evaluation." />
                )}
              </section>
            </>
          )}

          <footer className="footer">
            <span>VoltAI <span className="footer-dot">●</span> Battery voltage research</span>
            <span>Built for materials discovery</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

function StatCard({ icon: Icon, label, value, note }) {
  return (
    <div className="stat-card">
      <div className="stat-top">
        <span className="stat-icon"><Icon size={19} /></span>
        <span className="stat-indicator" />
      </div>
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value}</strong>
      <span className="stat-note">{note}</span>
    </div>
  );
}

function PageTitle({ eyebrow, title, desc }) {
  return (
    <div className="page-title">
      <div className="eyebrow">{eyebrow}</div>
      <h1>{title}</h1>
      <p>{desc}</p>
    </div>
  );
}

function EmptyState({ icon: Icon, title, text }) {
  return (
    <div className="empty-state">
      <span className="empty-icon"><Icon size={29} /></span>
      <strong>{title}</strong>
      <p>{text}</p>
    </div>
  );
}

function QuickAction({ icon: Icon, title, desc, onClick }) {
  return (
    <button className="quick-action" onClick={onClick}>
      <span className="quick-icon"><Icon size={18} /></span>
      <span className="quick-copy">
        <strong>{title}</strong>
        <small>{desc}</small>
      </span>
      <ArrowRight size={16} className="quick-arrow" />
    </button>
  );
}

function ToleranceChart({ data }) {
  return (
    <div className="chart-wrap">
      <ResponsiveContainer width="100%" height={250}>
        <BarChart data={data} margin={{ top: 12, right: 8, left: -18, bottom: 0 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="4 5" vertical={false} />
          <XAxis dataKey="name" tick={{ fill: "var(--muted)", fontSize: 12 }}
            axisLine={false} tickLine={false} />
          <YAxis domain={[0, 100]} tick={{ fill: "var(--muted)", fontSize: 11 }}
            axisLine={false} tickLine={false} />
          <Tooltip contentStyle={{
            background: "var(--surface)",
            color: "var(--text)",
            border: "1px solid var(--border)",
            borderRadius: 12
          }} />
          <Bar dataKey="value" name="Within tolerance (%)"
            fill="var(--accent)" radius={[7, 7, 0, 0]} maxBarSize={54} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export default App;

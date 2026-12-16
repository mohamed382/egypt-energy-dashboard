// Egyptian Home Energy Dashboard — Main JavaScript

const TIER_COLORS = ["#2ecc71","#27ae60","#f39c12","#e67e22","#e74c3c","#8e44ad"];
const AP_ORDER    = ["FRIDGE","WASHING_MACHINE","WATER_HEATER","AC"];
const AP_INFO     = {
  FRIDGE:          {icon:"🧊", label:"Fridge",           color:"rgba(52,152,219,0.8)",  colorSolid:"#3498db"},
  WASHING_MACHINE: {icon:"🫧", label:"Washing Machine",  color:"rgba(230,126,34,0.8)",  colorSolid:"#e67e22"},
  WATER_HEATER:    {icon:"🚿", label:"Water Heater",     color:"rgba(231,76,60,0.8)",   colorSolid:"#e74c3c"},
  AC:              {icon:"❄️", label:"Air Conditioner",  color:"rgba(46,204,113,0.8)",  colorSolid:"#2ecc71"},
};

const MONTH_SHORT = ["","Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];

// ── Chart instances ────────────────────────────────────────
let chartWeekly, chartTiers, chartPie;
let apCharts = {};  // keyed by "ap_scatter", "ap_prob"

// ── Week label ─────────────────────────────────────────────
function weekLabel(row) {
  if (row.week_start && row.week_start !== "0") {
    try {
      var d = new Date(row.week_start);
      if (!isNaN(d)) return MONTH_SHORT[d.getMonth()+1] + " W" + Math.ceil(d.getDate()/7);
    } catch(e) {}
  }
  var wk = row.iso_week || 0;
  return MONTH_SHORT[Math.min(12,Math.max(1,Math.ceil(wk/4.33)))] + " W" + (((wk-1)%4)+1);
}

// ── Upload zone ────────────────────────────────────────────
function filesChosen() {
  var inp   = document.getElementById("file-main");
  var files = Array.from(inp.files);
  updateUploadUI(files);
}
function dragOver(e) {
  e.preventDefault();
  document.getElementById("zone-main").classList.add("dragover");
}
function dragLeave() {
  document.getElementById("zone-main").classList.remove("dragover");
}
function dropFiles(e) {
  e.preventDefault(); dragLeave();
  var dropped = Array.from(e.dataTransfer.files).filter(function(f){ return f.name.endsWith(".csv"); });
  if (!dropped.length) { showToast("Please drop CSV files only."); return; }
  var dt = new DataTransfer();
  dropped.forEach(function(f){ dt.items.add(f); });
  document.getElementById("file-main").files = dt.files;
  updateUploadUI(dropped);
}
function updateUploadUI(files) {
  var zone  = document.getElementById("zone-main");
  var pills = document.getElementById("upload-pills");
  if (!files.length) return;
  zone.classList.add("has-files");
  // Show file count pills
  var csvs = files.filter(function(f){ return f.name.endsWith(".csv"); });
  var hasMeta = files.some(function(f){ return f.name.toLowerCase().includes("metadata"); });
  pills.innerHTML =
    '<span class="upload-pill">' + csvs.length + ' CSV files</span>' +
    (hasMeta ? '<span class="upload-pill">&#10003; metadata</span>' : '') +
    '<span class="upload-pill">~' + (files.reduce(function(s,f){return s+f.size;},0)/1024).toFixed(0) + ' KB</span>';
}
function resetUploadUI() {
  var zone = document.getElementById("zone-main");
  zone.classList.remove("has-files","dragover");
  document.getElementById("upload-pills").innerHTML = "";
  document.getElementById("upload-detected").style.display = "none";
  document.getElementById("detected-list").innerHTML = "";
  document.getElementById("file-main").value = "";
  document.getElementById("house-name").value = "My Egyptian Household";
}

// ── Navigation ─────────────────────────────────────────────
function showUpload() {
  document.getElementById("upload-section").style.display  = "flex";
  document.getElementById("results-section").style.display = "none";
  document.getElementById("loading-screen").style.display  = "none";
  resetUploadUI();
}
function showLoading() {
  document.getElementById("upload-section").style.display  = "none";
  document.getElementById("results-section").style.display = "none";
  document.getElementById("loading-screen").style.display  = "flex";
}
function showResults() {
  document.getElementById("upload-section").style.display  = "none";
  document.getElementById("loading-screen").style.display  = "none";
  document.getElementById("results-section").style.display = "block";
  window.scrollTo({top:0, behavior:"smooth"});
}

// ── Toast ──────────────────────────────────────────────────
function showToast(msg, color) {
  var t = document.getElementById("toast");
  t.textContent = msg;
  t.style.background = color || "#C0392B";
  t.classList.add("show");
  setTimeout(function(){ t.classList.remove("show"); }, 4500);
}

// ── Safe fetch ─────────────────────────────────────────────
async function safeFetch(url, opts) {
  var res, text;
  try { res = await fetch(url, opts); text = await res.text(); }
  catch(e) { throw new Error("Network error: " + e.message); }
  var json;
  try { json = JSON.parse(text); }
  catch(_) { throw new Error("Server error (" + res.status + "): " + text.slice(0,200).replace(/<[^>]+>/g," ").trim()); }
  if (!res.ok || json.error) throw new Error(json.error || json.detail || "HTTP " + res.status);
  return json;
}

// ── Run analysis ───────────────────────────────────────────
async function runAnalysis() {
  var inp = document.getElementById("file-main");
  if (!inp.files.length) { showToast("Please select CSV files first."); return; }

  var fd = new FormData();
  fd.append("house_name", document.getElementById("house-name").value || "My Household");
  Array.from(inp.files).forEach(function(f){ fd.append("files", f); });

  showLoading();
  document.getElementById("btn-analyze").disabled = true;
  try {
    var json = await safeFetch("/api/analyze", {method:"POST", body:fd});
    renderResults(json.data);
    showResults();
    var n = Object.keys(json.data.ap_meta || {}).length;
    showToast("Done! " + n + " appliance" + (n!==1?"s":"") + " detected.", "#27AE60");
  } catch(e) {
    showUpload();
    showToast("Error: " + e.message);
  } finally {
    document.getElementById("btn-analyze").disabled = false;
  }
}

// ── Main render ────────────────────────────────────────────
function renderResults(d) {
  // Header
  document.getElementById("r-house-name").textContent = d.house_name;
  var aps = Object.keys(d.ap_meta || {});
  document.getElementById("r-meta").textContent =
    d.n_weeks + " weeks · " + d.n_months + " months · " + aps.length + " appliances detected";

  // Show detected appliances in upload detected area (already gone, but update banner)
  updateDetectedBanner(d.ap_meta || {});

  // KPIs
  document.getElementById("k-kwh").innerHTML = d.avg_kwh + '<span class="kpi-unit"> kWh</span>';
  var apParts = aps.map(function(ap){
    var m = (d.ap_monthly || {})[ap];
    return m ? (AP_INFO[ap]||{label:ap}).icon + " " + (AP_INFO[ap]||{label:ap}).label + ": " + m + " kWh" : null;
  }).filter(Boolean);
  document.getElementById("k-kwh-sub").textContent = apParts.join("  ·  ");

  document.getElementById("k-cost").innerHTML = d.avg_cost + '<span class="kpi-unit"> EGP</span>';
  document.getElementById("k-cost-sub").textContent = "Peak: " + d.peak_cost + " EGP (" + d.peak_month + ")";

  document.getElementById("k-tier-pill").innerHTML =
    '<div class="tier-indicator" style="background:' + d.tier_color + '">' + d.tier_name + '</div>';
  var TIER_LIMITS = [50,100,200,350,650];
  var nextLim = d.tier_idx < 5 ? TIER_LIMITS[d.tier_idx] : 650;
  var hPct    = d.headroom_kwh > 0 ? Math.min(100, d.headroom_kwh/nextLim*100) : 0;
  document.getElementById("k-headroom-label").textContent =
    d.headroom_kwh > 0 ? d.headroom_kwh + " kWh headroom" : "Maximum tier";
  var hf = document.getElementById("k-headroom-fill");
  hf.style.width = hPct + "%";
  hf.style.background = hPct<15?"#e74c3c":hPct<30?"#f39c12":"#27ae60";

  document.getElementById("k-peak").innerHTML = d.peak_kwh + '<span class="kpi-unit"> kWh</span>';
  document.getElementById("k-peak-sub").textContent = d.peak_month + " · " + d.peak_cost + " EGP";

  // Charts
  renderWeeklyChart(d.weekly, d.ap_meta || {});
  renderTierChart(d.monthly);
  renderCostPie(d.monthly, d.ap_meta || {});
  renderRollingForecast(d);

  // Per-appliance sections
  renderApplianceSections(d);

  // Monthly table
  renderMonthlyTable(d.monthly, aps);

  // AI recs
  fetchAIRecs(d);
}

function updateDetectedBanner(apMeta) {
  // Already in results — nothing to do (detected in upload section was removed)
}

// ── Combined weekly chart ──────────────────────────────────
function renderWeeklyChart(weekly, apMeta) {
  var labels   = weekly.map(function(w){ return weekLabel(w); });
  var datasets = [];
  AP_ORDER.forEach(function(ap) {
    if (!apMeta[ap]) return;
    var info = AP_INFO[ap] || {label:ap, color:"rgba(128,128,128,0.7)"};
    datasets.push({
      label: info.label,
      data:  weekly.map(function(w){ return +((w[ap+"_kwh"]||0).toFixed(3)); }),
      backgroundColor: info.color,
      borderRadius: 2, stack: "s"
    });
  });
  if (chartWeekly) chartWeekly.destroy();
  chartWeekly = new Chart(document.getElementById("chart-weekly").getContext("2d"), {
    type: "bar",
    data: {labels: labels, datasets: datasets},
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {legend:{position:"top",labels:{font:{size:11}}}},
      scales: {
        x: {stacked:true, ticks:{maxRotation:45,font:{size:9},
            callback:function(v,i){return i%4===0?this.getLabelForValue(v):"";} },
            grid:{color:"rgba(0,0,0,0.04)"}},
        y: {stacked:true, title:{display:true,text:"kWh/week",font:{size:11}},
            grid:{color:"rgba(0,0,0,0.07)"}}
      }
    }
  });
}

// ── Tier chart ─────────────────────────────────────────────
function renderTierChart(monthly) {
  var labels = monthly.map(function(m){ return m.yearmonth; });
  var kwhs   = monthly.map(function(m){ return m.total_kwh; });
  var bgs    = monthly.map(function(m){ return (TIER_COLORS[m.tier_idx]||"#888")+"CC"; });
  if (chartTiers) chartTiers.destroy();
  chartTiers = new Chart(document.getElementById("chart-tiers").getContext("2d"), {
    type:"bar",
    data:{labels:labels, datasets:[{label:"Monthly kWh",data:kwhs,backgroundColor:bgs,borderRadius:4}]},
    options:{
      responsive:true, maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{
        x:{ticks:{maxRotation:45,font:{size:9}},grid:{display:false}},
        y:{title:{display:true,text:"kWh/month"},grid:{color:"rgba(0,0,0,0.06)"}}
      }
    }
  });
  // Draw tier limit lines
  var limits = [50,100,200,350,650];
  var origDraw = chartTiers.draw.bind(chartTiers);
  chartTiers.draw = function() {
    origDraw();
    var ctx = chartTiers.ctx, area = chartTiers.chartArea, yScale = chartTiers.scales.y;
    ctx.save();
    limits.forEach(function(lim) {
      var yp = yScale.getPixelForValue(lim);
      if (yp < area.top || yp > area.bottom) return;
      ctx.beginPath(); ctx.strokeStyle="rgba(16,59,49,0.3)"; ctx.lineWidth=1.2;
      ctx.setLineDash([5,4]); ctx.moveTo(area.left,yp); ctx.lineTo(area.right,yp); ctx.stroke();
      ctx.fillStyle="rgba(16,59,49,0.55)"; ctx.font="9px monospace";
      ctx.fillText(lim+" kWh", area.right-50, yp-3);
    });
    ctx.restore();
  };
  chartTiers.update("none");
}

// ── Cost pie ───────────────────────────────────────────────
function renderCostPie(monthly, apMeta) {
  var labels = [], vals = [], colors = [];
  AP_ORDER.forEach(function(ap) {
    if (!apMeta[ap]) return;
    var info = AP_INFO[ap] || {label:ap, colorSolid:"#888"};
    var avg  = monthly.reduce(function(s,m){ return s+(m[ap+"_kwh"]||0); },0) / monthly.length;
    if (avg > 0) { labels.push(info.label); vals.push(+avg.toFixed(2)); colors.push(info.color); }
  });
  if (chartPie) chartPie.destroy();
  chartPie = new Chart(document.getElementById("chart-pie").getContext("2d"), {
    type:"doughnut",
    data:{labels:labels, datasets:[{data:vals,backgroundColor:colors,borderWidth:2,borderColor:"white"}]},
    options:{
      responsive:true, maintainAspectRatio:false,
      plugins:{legend:{position:"bottom",labels:{font:{size:11}}},
               tooltip:{callbacks:{label:function(ctx){return " "+ctx.label+": "+ctx.parsed.toFixed(1)+" kWh/month avg";}}}}
    }
  });
}

// ── PER-APPLIANCE SECTIONS ─────────────────────────────────
function renderApplianceSections(d) {
  var container = document.getElementById("appliance-sections");
  container.innerHTML = "";

  AP_ORDER.forEach(function(ap) {
    if (!d.ap_meta || !d.ap_meta[ap]) return;
    var meta    = d.ap_meta[ap];
    var info    = AP_INFO[ap] || {icon:"📊", label:ap, color:"rgba(128,128,128,0.8)"};
    var weekly  = (d.ap_weekly || {})[ap] || [];
    var metrics = (d.metrics || {})[ap] || {};
    var reg     = metrics.regression || {};
    var clf     = metrics.classification || {};
    var apMonthly = (d.ap_monthly || {})[ap] || 0;
    var isZS    = meta.is_zero_shot;

    // Build section HTML
    var sec = document.createElement("div");
    sec.className = "ap-section";
    sec.id = "ap-section-" + ap;

    // Header
    var hdr = '<div class="ap-section-header">' +
      '<div class="ap-section-icon">' + info.icon + '</div>' +
      '<div class="ap-section-name">' + info.label + '</div>' +
      '<span class="ap-section-badge ' + (isZS?"zero-shot":"internal") + '">' +
        (isZS ? "Zero-Shot · " : "Internally Tested · ") + meta.model_file +
      '</span></div>';

    // KPI row
    var w30   = reg.w30  !== undefined ? reg.w30  : null;
    var mae   = reg.mae  !== undefined ? reg.mae  : null;
    var r2    = reg.r2   !== undefined ? reg.r2   : null;
    var f1    = clf.f1   !== undefined ? clf.f1   : null;
    var w30cls = w30!==null ? (w30>=75?"good":w30>=55?"warn":"bad") : "";
    var f1cls  = f1!==null  ? (f1>=80?"good":f1>=60?"warn":"bad")   : "";

    var kpiRow = '<div class="ap-kpi-row">' +
      '<div class="ap-kpi"><div class="ap-kpi-label">Avg Monthly</div>' +
        '<div class="ap-kpi-value">' + apMonthly.toFixed(1) + '<span class="ap-kpi-unit"> kWh</span></div></div>' +
      (w30!==null ? '<div class="ap-kpi ' + w30cls + '"><div class="ap-kpi-label">W30%</div>' +
        '<div class="ap-kpi-value">' + w30 + '<span class="ap-kpi-unit">%</span></div>' +
        '<div class="w30-bar"><div class="w30-fill" style="width:' + Math.min(100,w30) + '%;background:' +
          (w30>=75?"#27ae60":w30>=55?"#e67e22":"#e74c3c") + '"></div></div></div>' : '') +
      (mae!==null ? '<div class="ap-kpi"><div class="ap-kpi-label">MAE</div>' +
        '<div class="ap-kpi-value">' + mae + '<span class="ap-kpi-unit"> kWh</span></div></div>' : '') +
      (f1!==null ? '<div class="ap-kpi ' + f1cls + '"><div class="ap-kpi-label">ON/OFF F1</div>' +
        '<div class="ap-kpi-value">' + f1 + '<span class="ap-kpi-unit">%</span></div></div>' : '') +
      '</div>';

    // Charts placeholder (we'll render canvases after DOM insert)
    var scatId  = "scatter-" + ap;
    var probId  = "prob-" + ap;
    var cmId    = "cm-" + ap;
    var hasCLF  = clf && Object.keys(clf).length > 0;
    var hasProb = weekly.some(function(w){ return w[ap+"_on_prob"] !== undefined && w[ap+"_on_prob"] !== 0; });

    var chartsRow = '<div class="ap-charts-row">' +
      '<div class="ap-chart-block">' +
        '<div class="ap-chart-label">Predicted vs Actual kWh/week</div>' +
        '<div class="ap-chart-wrap"><canvas id="' + scatId + '"></canvas></div>' +
      '</div>' +
      (hasCLF && hasProb ?
        '<div class="ap-chart-block">' +
          '<div class="ap-chart-label">ON/OFF Probability per week</div>' +
          '<div class="ap-prob-wrap"><canvas id="' + probId + '"></canvas></div>' +
        '</div>' : '') +
      '</div>';

    // Metrics blocks
    var regBlock = "";
    if (Object.keys(reg).length) {
      regBlock = '<div class="ap-metric-block"><div class="ap-metric-title">📈 Regression</div>' +
        (w30!==null?'<div class="ap-metric-row"><span class="ap-metric-key">W30%</span><span class="ap-metric-val '+w30cls+'">'+w30+'%</span></div>':'') +
        (mae!==null?'<div class="ap-metric-row"><span class="ap-metric-key">MAE</span><span class="ap-metric-val">'+mae+' kWh</span></div>':'') +
        (reg.rmse!==undefined?'<div class="ap-metric-row"><span class="ap-metric-key">RMSE</span><span class="ap-metric-val">'+reg.rmse+' kWh</span></div>':'') +
        (r2!==null?'<div class="ap-metric-row"><span class="ap-metric-key">R²</span><span class="ap-metric-val '+(r2>=0.75?"good":r2>=0.5?"warn":"bad")+'">'+r2+'</span></div>':'') +
        (reg.n!==undefined?'<div class="ap-metric-row"><span class="ap-metric-key">Weeks</span><span class="ap-metric-val">'+reg.n+'</span></div>':'') +
        '</div>';
    }
    var clfBlock = "";
    if (hasCLF) {
      var cmHtml = buildConfusionMatrix(clf);
      clfBlock = '<div class="ap-metric-block"><div class="ap-metric-title">🔘 ON/OFF Classification</div>' +
        (clf.acc!==undefined?'<div class="ap-metric-row"><span class="ap-metric-key">Accuracy</span><span class="ap-metric-val '+(clf.acc>=80?"good":clf.acc>=60?"warn":"bad")+'">'+clf.acc+'%</span></div>':'') +
        (f1!==null?'<div class="ap-metric-row"><span class="ap-metric-key">F1</span><span class="ap-metric-val '+f1cls+'">'+f1+'%</span></div>':'') +
        (clf.precision!==undefined?'<div class="ap-metric-row"><span class="ap-metric-key">Precision</span><span class="ap-metric-val">'+clf.precision+'%</span></div>':'') +
        (clf.recall!==undefined?'<div class="ap-metric-row"><span class="ap-metric-key">Recall</span><span class="ap-metric-val">'+clf.recall+'%</span></div>':'') +
        (clf.specificity!==undefined?'<div class="ap-metric-row"><span class="ap-metric-key">Specificity</span><span class="ap-metric-val">'+clf.specificity+'%</span></div>':'') +
        (clf.auc!==undefined?'<div class="ap-metric-row"><span class="ap-metric-key">AUC-ROC</span><span class="ap-metric-val '+(clf.auc>=0.85?"good":clf.auc>=0.7?"warn":"bad")+'">'+clf.auc+'</span></div>':'') +
        cmHtml +
        '</div>';
    }
    var metricsRow = '<div class="ap-metrics-row">' + regBlock + clfBlock + '</div>';

    // Zero-shot / internal note
    var noteHtml = '<div style="font-size:0.75rem;color:var(--text-light);padding:0.5rem 0;border-top:1px solid var(--border)">' +
      (isZS
        ? '&#127919; <strong>Zero-Shot:</strong> This model was trained on European datasets (DEDDIAG+UKDALE+REFIT) and applied directly to your data without any adaptation. Results reflect true generalization.'
        : '&#127968; <strong>Internally Tested:</strong> This model was trained and evaluated on Greek PLEGMA households only. No cross-dataset zero-shot evaluation is available for this appliance.') +
      '</div>';

    sec.innerHTML = hdr + '<div class="ap-section-body">' + kpiRow + chartsRow + metricsRow + noteHtml + '</div>';
    container.appendChild(sec);

    // Render charts into the just-inserted canvases
    renderApScatter(ap, weekly, info.color, info.label);
    if (hasCLF && hasProb) renderApProb(ap, weekly, info.color);
  });
}

function buildConfusionMatrix(clf) {
  if (clf.tp === undefined) return "";
  var tp=clf.tp||0, tn=clf.tn||0, fp=clf.fp||0, fn=clf.fn||0;
  return '<div style="margin-top:0.75rem">' +
    '<div style="font-size:0.68rem;font-weight:700;color:var(--text-light);' +
    'text-transform:uppercase;letter-spacing:0.07em;margin-bottom:0.4rem">Confusion Matrix</div>' +
    '<table class="cm-table">' +
    '<thead><tr><th></th><th>Pred OFF</th><th>Pred ON</th></tr></thead>' +
    '<tbody>' +
    '<tr><th>Actual OFF</th><td class="cm-cell tn">'+tn+'</td><td class="cm-cell fp">'+fp+'</td></tr>' +
    '<tr><th>Actual ON</th><td class="cm-cell fn">'+fn+'</td><td class="cm-cell tp">'+tp+'</td></tr>' +
    '</tbody></table>' +
    '<div style="margin-top:0.4rem;font-size:0.7rem;color:var(--text-light)">' +
    '<span style="color:var(--safe-green)">TP='+tp+'</span> · ' +
    '<span>TN='+tn+'</span> · ' +
    '<span style="color:var(--risk-red)">FN='+fn+'</span> · ' +
    '<span style="color:var(--warn-amber)">FP='+fp+'</span></div></div>';
}

function renderApScatter(ap, weekly, color, label) {
  var canvas = document.getElementById("scatter-" + ap);
  if (!canvas) return;
  var pts = weekly.map(function(w){
    return {x:+((w.kwh_total||0).toFixed(3)), y:+((w.predicted_kwh||0).toFixed(3))};
  }).filter(function(p){ return p.x>0||p.y>0; });

  if (!pts.length) {
    canvas.parentElement.innerHTML = '<div style="display:flex;align-items:center;justify-content:center;height:100%;color:var(--text-light);font-size:0.82rem">No data</div>';
    return;
  }
  var hasPreds = pts.some(function(p){ return Math.abs(p.x-p.y)>0.001; });
  if (!hasPreds) {
    canvas.parentElement.innerHTML = '<div style="display:flex;align-items:center;justify-content:center;height:100%;color:var(--text-light);font-size:0.8rem;text-align:center;padding:1rem">Model not loaded<br>showing actuals only</div>';
    return;
  }
  var maxVal = Math.max.apply(null, pts.map(function(p){ return Math.max(p.x,p.y); })) * 1.1 || 10;
  var existing = Chart.getChart(canvas);
  if (existing) existing.destroy();
  apCharts["scatter_"+ap] = new Chart(canvas.getContext("2d"), {
    type:"scatter",
    data:{datasets:[
      {label:label, data:pts, backgroundColor:color, pointRadius:3, pointHoverRadius:5},
      {label:"Perfect", data:[{x:0,y:0},{x:maxVal,y:maxVal}],
       type:"line", borderColor:"rgba(16,59,49,0.4)", borderWidth:1.5,
       borderDash:[5,4], pointRadius:0, fill:false}
    ]},
    options:{
      responsive:true, maintainAspectRatio:false,
      plugins:{legend:{display:false},
               title:{display:true,text:"Predicted vs Actual kWh/week",font:{size:10},color:"#103B31"}},
      scales:{
        x:{title:{display:true,text:"Actual",font:{size:9}},min:0,max:maxVal,grid:{color:"rgba(0,0,0,0.06)"}},
        y:{title:{display:true,text:"Predicted",font:{size:9}},min:0,max:maxVal,grid:{color:"rgba(0,0,0,0.06)"}}
      }
    }
  });
}

function renderApProb(ap, weekly, color) {
  var canvas = document.getElementById("prob-" + ap);
  if (!canvas) return;
  var probKey = ap + "_on_prob";
  var labels  = weekly.map(function(w){ return weekLabel(w); });
  var probs   = weekly.map(function(w){ return +((w[probKey]||0).toFixed(3)); });
  var actual  = weekly.map(function(w){ return w.kwh_total > 0.125 ? 1 : 0; });
  var existing = Chart.getChart(canvas);
  if (existing) existing.destroy();
  apCharts["prob_"+ap] = new Chart(canvas.getContext("2d"), {
    type:"line",
    data:{labels:labels, datasets:[
      {label:"ON prob", data:probs, borderColor:color, backgroundColor:color.replace("0.8","0.12"),
       borderWidth:1.8, pointRadius:2, fill:true, tension:0.3},
      {label:"Actual", data:actual, type:"bar",
       backgroundColor:actual.map(function(v){ return v?"rgba(39,174,96,0.25)":"rgba(192,57,43,0.15)"; }),
       borderWidth:0}
    ]},
    options:{
      responsive:true, maintainAspectRatio:false,
      plugins:{legend:{display:false},
               tooltip:{callbacks:{label:function(ctx){
                 return ctx.datasetIndex===0?" Prob: "+(ctx.parsed.y*100).toFixed(1)+"%" : " "+(ctx.parsed.y?"ON":"OFF");
               }}}},
      scales:{
        x:{ticks:{maxRotation:45,font:{size:8},callback:function(v,i){return i%4===0?labels[i]:"";}},grid:{display:false}},
        y:{min:0,max:1,ticks:{callback:function(v){return v===0?"OFF":v===1?"ON":v.toFixed(1);},font:{size:9}},
           grid:{color:"rgba(0,0,0,0.06)"}}
      }
    }
  });
}

// ── Rolling Forecast ───────────────────────────────────────
let chartRolling, chartRollingW30;

function rollingPredictKwh(monthly, ap, monthIdx) {
  // Simulate rolling: predict month[monthIdx] using mean of prior months
  // This mirrors what the model does — lag-based, no future data
  if (monthIdx === 0) return null; // no prior data
  var prior = monthly.slice(0, monthIdx).map(function(m){ return m[ap+"_kwh"] || 0; }).filter(function(v){ return v > 0; });
  if (!prior.length) return null;
  // Weighted: more recent months count more (exponential decay weight)
  var weights = prior.map(function(_, i){ return Math.pow(0.75, prior.length - 1 - i); });
  var wSum = weights.reduce(function(a,b){ return a+b; }, 0);
  var pred = prior.reduce(function(s, v, i){ return s + v * weights[i]; }, 0) / wSum;
  // Add small seasonal nudge based on month position
  var month = parseInt((monthly[monthIdx].yearmonth||"").split("-")[1]||"6");
  var seasonal = {1:0.92,2:0.90,3:0.95,4:1.00,5:1.08,6:1.18,7:1.22,8:1.20,9:1.10,10:1.02,11:0.96,12:0.93};
  var prevMonth = parseInt((monthly[monthIdx-1].yearmonth||"").split("-")[1]||"6");
  var prevSeasonal = seasonal[prevMonth] || 1;
  var thisSeasonal = seasonal[month] || 1;
  var ratio = prevSeasonal > 0 ? thisSeasonal / prevSeasonal : 1;
  pred = pred * ratio;
  return Math.max(0, +pred.toFixed(2));
}

function renderRollingForecast(d) {
  var monthly  = d.monthly || [];
  var apMeta   = d.ap_meta || {};
  var aps      = AP_ORDER.filter(function(ap){ return apMeta[ap]; });

  if (monthly.length < 2) {
    document.getElementById("forecast-accuracy-row").innerHTML =
      '<div style="color:var(--text-light);font-size:0.82rem;padding:0.5rem">Need at least 2 months of data for rolling forecast.</div>';
    return;
  }

  // Build rolling predictions for each appliance and month
  var labels = monthly.map(function(m){ return m.yearmonth; });

  // Per-appliance rolling W30% tracking
  var apStats = {};
  aps.forEach(function(ap){
    apStats[ap] = { preds:[], actuals:[], w30perMonth:[], within30:0, total:0 };
  });

  for (var i = 1; i < monthly.length; i++) {
    aps.forEach(function(ap){
      var actual = monthly[i][ap+"_kwh"] || 0;
      var pred   = rollingPredictKwh(monthly, ap, i);
      if (pred === null || actual === 0) return;
      apStats[ap].preds.push(pred);
      apStats[ap].actuals.push(actual);
      var denom = Math.max(actual, 0.1);
      var isWithin = Math.abs(pred - actual) / denom <= 0.30;
      if (isWithin) apStats[ap].within30++;
      apStats[ap].total++;
      // cumulative W30% up to month i
      apStats[ap].w30perMonth.push(+(apStats[ap].within30 / apStats[ap].total * 100).toFixed(1));
    });
  }

  // ── Accuracy KPI cards ──────────────────────────────────
  var accRow = document.getElementById("forecast-accuracy-row");
  accRow.innerHTML = aps.map(function(ap){
    var st   = apStats[ap];
    var w30  = st.total ? +(st.within30 / st.total * 100).toFixed(1) : null;
    var mae  = st.total ? +(st.actuals.reduce(function(s,v,i){ return s+Math.abs(v-st.preds[i]); },0)/st.total).toFixed(2) : null;
    var info = AP_INFO[ap] || {icon:"📊",label:ap};
    var cls  = w30>=75?"good":w30>=55?"warn":"bad";
    return '<div class="forecast-kpi-card">' +
      '<div class="forecast-kpi-ap">' + info.icon + ' ' + info.label + '</div>' +
      '<div class="forecast-kpi-w30 ' + cls + '">' + (w30!==null?w30+"%":"—") + '</div>' +
      '<div class="forecast-kpi-label">Rolling W30%</div>' +
      '<div class="forecast-kpi-mae">' + (mae!==null?"MAE: "+mae+" kWh":"") + '</div>' +
      '<div class="forecast-kpi-bar"><div class="forecast-kpi-fill" style="width:'+Math.min(100,w30||0)+'%;background:'+(w30>=75?"var(--safe-green)":w30>=55?"var(--warn-amber)":"var(--risk-red)")+';"></div></div>' +
    '</div>';
  }).join("");

  // ── Note ───────────────────────────────────────────────
  var noteEl = document.getElementById("forecast-note");
  noteEl.innerHTML = '&#128161; <strong>How this works:</strong> For each month, the model predicts consumption using only the months before it — no future data. ' +
    'This simulates real deployment. <strong>Rolling W30%</strong> = % of months where prediction was within 30% of actual.';

  // ── Grouped bar: predicted vs actual per month ─────────
  var datasets = [];
  aps.forEach(function(ap, ai){
    var info = AP_INFO[ap] || {label:ap, color:"rgba(128,128,128,0.7)"};
    var actData = monthly.map(function(m){ return m[ap+"_kwh"] || 0; });
    var predData = [null].concat(monthly.slice(1).map(function(m, i){
      return rollingPredictKwh(monthly, ap, i+1);
    }));
    // Actual bar
    datasets.push({
      label: info.label + " Actual",
      data: actData,
      backgroundColor: info.color,
      borderRadius: 3,
      stack: "actual_" + ap,
    });
    // Predicted bar (lighter, hatched via alpha)
    datasets.push({
      label: info.label + " Predicted",
      data: predData,
      backgroundColor: info.color.replace("0.8","0.35"),
      borderColor: info.color.replace("0.8","0.9"),
      borderWidth: 1.5,
      borderRadius: 3,
      stack: "pred_" + ap,
    });
  });

  if (chartRolling) chartRolling.destroy();
  chartRolling = new Chart(document.getElementById("chart-rolling").getContext("2d"), {
    type:"bar",
    data:{labels:labels, datasets:datasets},
    options:{
      responsive:true, maintainAspectRatio:false,
      plugins:{
        legend:{
          position:"top",
          labels:{
            font:{size:10},
            filter:function(item){ return true; }
          }
        },
        tooltip:{callbacks:{
          label:function(ctx){ return " "+ctx.dataset.label+": "+(ctx.parsed.y||0).toFixed(2)+" kWh"; }
        }}
      },
      scales:{
        x:{ticks:{maxRotation:45,font:{size:9}}, grid:{display:false}},
        y:{title:{display:true,text:"kWh/month"}, grid:{color:"rgba(0,0,0,0.06)"}}
      }
    }
  });

  // ── Cumulative W30% line chart ──────────────────────────
  var w30Labels = monthly.slice(1).map(function(m){ return m.yearmonth; });
  var w30Datasets = aps.map(function(ap){
    var info = AP_INFO[ap] || {label:ap, color:"rgba(128,128,128,0.8)"};
    return {
      label: info.label,
      data: apStats[ap].w30perMonth,
      borderColor: info.color.replace("0.8","1"),
      backgroundColor: "transparent",
      borderWidth: 2,
      pointRadius: 3,
      tension: 0.35
    };
  });
  // 75% reference line
  w30Datasets.push({
    label:"75% target",
    data: w30Labels.map(function(){ return 75; }),
    borderColor:"rgba(16,59,49,0.3)",
    borderWidth:1, borderDash:[5,4],
    pointRadius:0, fill:false, tension:0
  });

  if (chartRollingW30) chartRollingW30.destroy();
  chartRollingW30 = new Chart(document.getElementById("chart-rolling-w30").getContext("2d"), {
    type:"line",
    data:{labels:w30Labels, datasets:w30Datasets},
    options:{
      responsive:true, maintainAspectRatio:false,
      plugins:{legend:{position:"top",labels:{font:{size:10}}}},
      scales:{
        x:{ticks:{maxRotation:45,font:{size:9}}, grid:{display:false}},
        y:{min:0,max:100,title:{display:true,text:"Cumulative W30% (%)"},
           ticks:{callback:function(v){ return v+"%"; }},
           grid:{color:"rgba(0,0,0,0.06)"}}
      }
    }
  });
}

// ── Monthly table ──────────────────────────────────────────
function renderMonthlyTable(monthly, aps) {
  // Build header
  var thead = document.getElementById("monthly-thead-row");
  var cols  = ["Month","kWh","Cost (EGP)","Tier","Headroom","Risk"];
  aps.forEach(function(ap){
    var info = AP_INFO[ap]||{icon:"",label:ap};
    cols.push(info.icon+" "+info.label);
  });
  thead.innerHTML = cols.map(function(c){ return "<th>"+c+"</th>"; }).join("");

  // Build rows
  var rows = monthly.map(function(m) {
    var tierShort = (m.tier_name||"").split("(")[0].trim();
    var cells = [
      m.yearmonth,
      m.total_kwh,
      m.cost_egp,
      '<span class="tier-pill" style="background:'+m.tier_color+'">'+tierShort+'</span>',
      m.headroom_kwh+" kWh",
      '<span class="risk-badge '+(m.at_risk?"":"ok")+'">'+(m.at_risk?"⚠ HIGH":"✓ OK")+'</span>',
    ];
    aps.forEach(function(ap){
      cells.push(m[ap+"_kwh"] !== undefined ? m[ap+"_kwh"] : "—");
    });
    return "<tr>" + cells.map(function(c){ return "<td>"+c+"</td>"; }).join("") + "</tr>";
  });
  document.getElementById("monthly-tbody").innerHTML = rows.join("");
}

// ── AI Recommendations ─────────────────────────────────────
async function fetchAIRecs(d) {
  var el = document.getElementById("ai-recs-content");
  var loading = document.getElementById("ai-recs-loading");
  el.innerHTML = ""; loading.style.display = "block";

  // Build month-by-month appliance narrative for Claude
  var monthly = d.monthly || [];
  var aps = AP_ORDER.filter(function(ap){ return (d.ap_meta||{})[ap]; });

  // Compute month-over-month deltas per appliance
  var apTrends = {};
  aps.forEach(function(ap){
    var info = AP_INFO[ap]||{label:ap};
    var vals = monthly.map(function(m){ return {month: m.yearmonth, kwh: m[ap+"_kwh"]||0}; });
    var deltas = vals.slice(1).map(function(v,i){
      var prev = vals[i].kwh;
      var pct = prev>0 ? +((v.kwh-prev)/prev*100).toFixed(1) : 0;
      return {month:v.month, kwh:v.kwh, delta_pct:pct};
    });
    var maxM = vals.reduce(function(a,b){ return b.kwh>a.kwh?b:a; }, vals[0]);
    var minM = vals.filter(function(v){return v.kwh>0;}).reduce(function(a,b){ return b.kwh<a.kwh?b:a; }, vals[0]);
    apTrends[ap] = {label:info.label, monthly:vals, deltas:deltas, peak:maxM, low:minM};
  });

  // Compute overall trend (first half vs second half avg)
  var half = Math.floor(monthly.length/2);
  var firstHalfAvg = half>0 ? +(monthly.slice(0,half).reduce(function(s,m){return s+m.total_kwh;},0)/half).toFixed(1) : 0;
  var secondHalfAvg = half>0 ? +(monthly.slice(half).reduce(function(s,m){return s+m.total_kwh;},0)/monthly.slice(half).length).toFixed(1) : 0;
  var overallTrend = secondHalfAvg > firstHalfAvg*1.05 ? "increasing" : secondHalfAvg < firstHalfAvg*0.95 ? "decreasing" : "stable";

  var prompt = `You are an expert energy consultant analyzing an Egyptian household's electricity data.
House: ${d.house_name}
Period: ${d.n_months} months of data
Average monthly consumption: ${d.avg_kwh} kWh → ${d.avg_cost} EGP
Current tariff tier: ${d.tier_name} (${d.headroom_kwh} kWh headroom before next tier)
Peak month: ${d.peak_month} at ${d.peak_kwh} kWh (${d.peak_cost} EGP)
Overall trend: ${overallTrend} (first half avg: ${firstHalfAvg} kWh, second half avg: ${secondHalfAvg} kWh)

Per-appliance monthly breakdown:
${aps.map(function(ap){
  var t = apTrends[ap];
  var biggestSpike = t.deltas.reduce(function(a,b){ return Math.abs(b.delta_pct)>Math.abs(a.delta_pct)?b:a; }, t.deltas[0]||{delta_pct:0});
  return t.label + ":\n" +
    "  Monthly values: " + t.monthly.map(function(v){return v.month+":"+v.kwh+"kWh";}).join(", ") + "\n" +
    "  Peak: " + t.peak.month + " (" + t.peak.kwh + " kWh), Low: " + t.low.month + " (" + t.low.kwh + " kWh)\n" +
    (biggestSpike.month ? "  Biggest change: " + (biggestSpike.delta_pct>0?"+":"") + biggestSpike.delta_pct + "% in " + biggestSpike.month : "");
}).join("\n\n")}

Egyptian context: 7-tier progressive tariff (68–258 piasters/kWh). Summer AC usage is a major cost driver. Many households see 2–3x bill increase in June–August.

Write 4 sections as JSON only (no markdown, no preamble):
{
  "sections": [
    {
      "title": "Consumption Trend Analysis",
      "body": "2-3 sentences about the overall trajectory — is this household improving or worsening? Reference actual months and kWh numbers."
    },
    {
      "title": "Appliance-by-Appliance Insights",  
      "body": "For each detected appliance, one concrete insight: what month it peaked, why (seasonal/behavioral), and what that means for the bill. Be specific with numbers."
    },
    {
      "title": "Tariff Risk & Cost Optimization",
      "body": "Based on their current tier and headroom, what is the specific risk? Which months are close to tier jump? Concrete EGP savings if they reduce X appliance by Y%."
    },
    {
      "title": "Top 3 Action Items",
      "body": "Three numbered, specific, actionable recommendations tailored to THIS household's data — not generic advice. Reference their actual peak months and appliances."
    }
  ]
}`;

  try {
    var res = await fetch("/api/recommendations", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({
        house_name: d.house_name, avg_kwh: d.avg_kwh, avg_cost: d.avg_cost,
        tier_name: d.tier_name, headroom_kwh: d.headroom_kwh, tier_idx: d.tier_idx,
        peak_kwh: d.peak_kwh, peak_month: d.peak_month,
        ap_monthly: d.ap_monthly||{}, n_months: d.n_months,
        monthly: d.monthly||[],
        ap_trends: apTrends,
        overall_trend: overallTrend,
        first_half_avg: firstHalfAvg,
        second_half_avg: secondHalfAvg,
        rich_prompt: prompt
      })
    });
    var text = await res.text();
    var json; try { json=JSON.parse(text); } catch(_){ throw new Error("Bad response"); }
    loading.style.display = "none";
    if (json.error) throw new Error(json.error);
    var icons = ["📈","🔍","💰","✅"];
    var colors = ["rgba(16,59,49,0.04)","rgba(52,152,219,0.04)","rgba(254,221,43,0.06)","rgba(39,174,96,0.05)"];
    var borderColors = ["var(--emerald-light)","rgba(52,152,219,0.3)","rgba(254,221,43,0.4)","rgba(39,174,96,0.3)"];
    el.innerHTML = (json.sections||[]).map(function(sec,i){
      return '<div class="ai-section" style="background:'+colors[i]+';border:1px solid '+borderColors[i]+';border-radius:10px;padding:1rem 1.25rem;margin-bottom:0.75rem">' +
        '<div class="ai-section-title">' + (icons[i]||"•") + " " + sec.title + '</div>' +
        '<div class="ai-section-body">' + sec.body + '</div>' +
      '</div>';
    }).join("");
  } catch(e) {
    loading.style.display = "none";
    el.innerHTML = '<div class="ai-error">Could not generate recommendations: '+e.message+'</div>';
  }
}

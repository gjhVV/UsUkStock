/* UsUkStock AI Quant Studio — Interactive GitHub Pages Frontend */

const STATE = {
  snapshot: null,
  scorecardMode: "actual",
  studioAsset: "TQQQ",
  studioPeriod: "actual",
  studioWindow: "ALL",
  studioScale: "logarithmic",
  tradeFilter: "ALL",
  evoAsset: "TQQQ",
  evoSubview: "research",
  portKey: "master_us_uk",
  capitalDialSpan: "oos",
  simCapital: 10000,
  simCurrency: "USD",
  charts: {},
};

const GENOME_LABELS = {
  sma_anchor: "장기 추세선 (SMA)",
  trend_entry_buf_pct: "상승장 진입 버퍼 (%)",
  trend_exit_buf_pct: "하락장 이탈 버퍼 (%)",
  vol_target_ann: "목표 실현변동성 (연율%)",
  vol_scale_power: "변동성 감속 강도",
  vix_term_brake: "VIX/VIX3M 백워데이션 컷",
  vix_panic_cut: "VIX 공포 전량방어 컷",
  wavelet_chop_th: "웨이블릿 노이즈 임계치",
  wavelet_dampen: "횡보 노이즈 감속 배수",
  kalman_boost: "칼만·스퀴즈 가속 보너스",
  dip_rsi2_th: "스나이퍼 RSI(2) 임계치",
  dip_z20_th: "스나이퍼 Z-Score 임계치",
  dip_alloc: "스나이퍼 반등 투입 비중",
  dip_exit_rsi2: "스나이퍼 익절 RSI(2)",
  euphoria_z20_th: "과열 익절 Z-Score",
  euphoria_rsi14_th: "과열 익절 RSI(14)",
  euphoria_trim_to: "과열 시 축소 목표비중",
  atr_trail_mult: "ATR 트레일링 스탑 배수",
  post_stop_days: "손절 후 쿨다운 (거래일)",
  ml_weight: "AI 안전확률 반영 가중치",
  min_rebalance_delta: "리밸런싱 데드밴드",
  vol_exp_th: "단기변동성 팽창 임계",
  vol_exp_dampen: "변동성 팽창 감속배수",
  box2_breakout_th: "와치독 Box2 돌파 임계(%)",
  box2_boost: "Box2·MACD 돌파 보너스",
  tnx_shock_th_bp: "미10년물 금리쇼크(bp)",
  tnx_shock_dampen: "금리쇼크 방어 감속배수",
  fast_trim_rsi5: "단기과열 분할익절 RSI(5)",
  fast_trim_to: "단기과열 축소 목표비중",
  fg_fear_th: "극단공포 반등 임계 (F&G)",
  fg_fear_floor: "극단공포 최소 비중",
  chop14_th: "횡보장 CHOP(14) 임계",
  chop14_dampen: "횡보장 CHOP 감속배수",
  adx14_th: "추세강도 ADX(14) 임계",
  adx14_boost: "강추세 ADX·DI+ 보너스",
  meta_weight: "Meta-Label 베팅조절 강도",
  moe_calm_boost: "MoE 강세전문가 가속",
  moe_stress_dampen: "MoE 방어전문가 감속배수",
  pulse_ftd_boost: "Market Pulse FTD 복귀 가속",
};

const REGIME_KR = {
  BULL_CALM: "강세 안정 (BULL CALM)",
  BULL_VOLATILE: "강세 변동 (BULL VOL)",
  CHOPPY_TRANSITION: "전환·횡보 (CHOPPY)",
  BEAR_DEFENSE: "약세 방어 (BEAR)",
  PANIC_CAPITULATION: "패닉 투매 (CAPITULATION)",
};

const fmtPct = (v, digits = 1, showPlus = true) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  const sign = showPlus && n > 0 ? "+" : "";
  return `${sign}${n.toFixed(digits)}%`;
};

const fmtNum = (v, digits = 2) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
};

const clsSign = (v) => (Number(v) > 0 ? "pos" : Number(v) < 0 ? "neg" : "");

function destroyChart(id) {
  if (STATE.charts[id]) {
    STATE.charts[id].destroy();
    delete STATE.charts[id];
  }
}

async function init() {
  try {
    const [resp, kisResp, ibkrResp] = await Promise.all([
      fetch(`./data/dashboard_snapshot.json?t=${Date.now()}`),
      fetch(`./data/kis_paper_ledger.json?t=${Date.now()}`).catch(() => null),
      fetch(`./data/ibkr_paper_ledger.json?t=${Date.now()}`).catch(() => null),
    ]);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    STATE.snapshot = await resp.json();
    if (kisResp && kisResp.ok) {
      STATE.kisLedger = await kisResp.json().catch(() => null);
    }
    if (ibkrResp && ibkrResp.ok) {
      STATE.ibkrLedger = await ibkrResp.json().catch(() => null);
    }
    wireEvents();
    renderAll();
  } catch (err) {
    document.getElementById("meta-market-date").textContent = `데이터 로드 실패: ${err.message}`;
  }
}

function wireEvents() {
  // Main tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("is-active", p.id === `tab-${tab}`);
      });
      if (tab === "studio") renderStudio();
      if (tab === "evolution") renderUnifiedEvolutionLab();
      if (tab === "portfolio") renderPortfolio();
      if (tab === "kis") renderKisPaper();
      if (tab === "audit") renderAudit();
    });
  });

  // Unified Evolution / Research sub-view toggle
  document.querySelectorAll("#evo-subview-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.evoSubview = btn.dataset.subview;
      renderUnifiedEvolutionLab();
    });
  });

  // Scorecard mode
  document.querySelectorAll("#scorecard-mode .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.scorecardMode = btn.dataset.mode;
      btn.parentElement.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderScorecard();
    });
  });

  // Studio toggles
  document.querySelectorAll("#studio-period-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.studioPeriod = btn.dataset.period;
      btn.parentElement.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderStudio();
    });
  });

  document.querySelectorAll("#studio-window-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.studioWindow = btn.dataset.win;
      btn.parentElement.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderStudio();
    });
  });

  document.querySelectorAll("#studio-scale-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.studioScale = btn.dataset.scale;
      btn.parentElement.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderStudio();
    });
  });

  document.querySelectorAll("#trade-filter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.tradeFilter = btn.dataset.side;
      btn.parentElement.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderTradesTable();
    });
  });

  // Research Lab filters
  document.querySelectorAll("#rlab-asset-filter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.rlabAssetFilter = btn.dataset.asset;
      btn.parentElement.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderResearchRoundsTable();
    });
  });

  document.querySelectorAll("#rlab-verdict-filter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.rlabVerdictFilter = btn.dataset.verdict;
      btn.parentElement.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderResearchRoundsTable();
    });
  });

  // Portfolio simulator inputs
  document.getElementById("sim-capital").addEventListener("input", (e) => {
    STATE.simCapital = Math.max(100, Number(e.target.value) || 10000);
    renderPortfolio();
  });
  document.getElementById("sim-currency").addEventListener("change", (e) => {
    STATE.simCurrency = e.target.value;
    renderPortfolio();
  });
}

function renderUnifiedEvolutionLab() {
  const resPane = document.getElementById("evo-subview-research");
  const dnaPane = document.getElementById("evo-subview-dna");
  const mode = STATE.evoSubview || "research";
  document.querySelectorAll("#evo-subview-toggle .seg-btn").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.subview === mode);
  });
  if (resPane) resPane.style.display = mode === "research" ? "" : "none";
  if (dnaPane) dnaPane.style.display = mode === "dna" ? "" : "none";
  if (mode === "research") {
    renderResearchLab();
  } else {
    renderEvolution();
  }
}

function renderAll() {
  renderMacroAndHero();
  renderCommandCards();
  renderBenchmarks();
  renderScorecard();
  buildAssetPills();
  renderAudit();
  document.getElementById("footer-generated").textContent = `Updated UTC: ${STATE.snapshot.meta.generated_at.slice(0, 19).replace("T", " ")}`;
}

function renderMacroAndHero() {
  const { meta, assets, portfolios, research_lab } = STATE.snapshot;
  const mp = meta.macro_pulse;
  document.getElementById("meta-market-date").textContent = `기준일 ${meta.market_date} · ${meta.evolution_mode}`;

  const vtState = mp.vix_term_ratio < 0.96 ? "콘탱고(안정)" : mp.vix_term_ratio > 1.02 ? "백워데이션(경계)" : "중립";
  const vtCls = mp.vix_term_ratio < 0.96 ? "pos" : mp.vix_term_ratio > 1.02 ? "neg" : "warn";

  const ph = meta.pipeline_health;
  const phBadge = ph
    ? `<span class="macro-pill">AI 헬스<strong class="${ph.all_assets_ok ? "pos" : "neg"}">${ph.active_ml_count}/5 ACTIVE · AUC ${ph.avg_ml_auc.toFixed(3)}</strong></span>`
    : "";
  const fgVal = mp.fear_greed;
  const fgCls = fgVal <= 20 ? "neg" : fgVal >= 75 ? "pos" : "";
  const fgBadge = fgVal !== undefined
    ? `<span class="macro-pill">공포탐욕<strong class="${fgCls}">${Number(fgVal).toFixed(0)}/100</strong></span>`
    : "";
  const pulseLbl = mp.market_pulse_label;
  const pulseMap = { UPTREND: ["🟢 상승추세", "pos"], UNDER_PRESSURE: ["🟡 매물압박", "warn"], CORRECTION: ["🔴 조정국면", "neg"] };
  const [pTxt, pCls] = pulseMap[pulseLbl] || ["🟢 상승추세", "pos"];
  const pulseBadge = pulseLbl
    ? `<span class="macro-pill">Market Pulse<strong class="${pCls}">${pTxt} (DD ${mp.pulse_spy_dd ?? 0}/${mp.pulse_qqq_dd ?? 0})</strong></span>`
    : "";

  const rlabBadge = research_lab
    ? `<span class="macro-pill" id="pill-research-jump" style="cursor:pointer;" title="통합 AI 자가진화 연구실로 이동">🧬 진화실<strong class="pos">${research_lab.total_rounds || 0}실험 · ${research_lab.total_promotions || 0}승격</strong></span>`
    : "";

  document.getElementById("macro-pills").innerHTML = `
    ${rlabBadge}
    ${pulseBadge}
    <span class="macro-pill">VIX<strong>${mp.vix.toFixed(1)}</strong></span>
    <span class="macro-pill">VIX/VIX3M<strong class="${vtCls}">${mp.vix_term_ratio.toFixed(3)} (${vtState})</strong></span>
    <span class="macro-pill">US 10Y<strong>${mp.tnx_10y.toFixed(2)}%</strong></span>
    <span class="macro-pill">QQQ<strong>$${mp.qqq_close.toFixed(2)}</strong></span>
    <span class="macro-pill">SOXX<strong>$${mp.soxx_close.toFixed(2)}</strong></span>
    <span class="macro-pill">SPY vs 200MA<strong class="${clsSign(mp.spy_dist200_pct)}">${fmtPct(mp.spy_dist200_pct, 1)}</strong></span>
    ${fgBadge}
    ${phBadge}
  `;

  const jumpPill = document.getElementById("pill-research-jump");
  if (jumpPill) {
    jumpPill.addEventListener("click", () => {
      STATE.evoSubview = "research";
      document.querySelector('.tab-btn[data-tab="evolution"]')?.click();
    });
  }

  // Hero KPIs
  const order = meta.asset_order;
  const beatActual = order.filter((k) => assets[k].actual_backtest.metrics.alpha_cagr_pct > 0).length;
  const avgAlphaAct = order.reduce((s, k) => s + assets[k].actual_backtest.metrics.alpha_cagr_pct, 0) / order.length;
  const avgOosAlpha = order.reduce((s, k) => s + assets[k].evolution.champion_oos_metrics.alpha_cagr_pct, 0) / order.length;
  const master = portfolios.master_us_uk?.metrics;

  document.getElementById("hero-kpis").innerHTML = `
    <div class="hero-kpi">
      <span class="hero-kpi-label">단순보유 초과 달성</span>
      <span class="hero-kpi-val pos">${beatActual} / ${order.length} 종목</span>
    </div>
    <div class="hero-kpi">
      <span class="hero-kpi-label">실거래 평균 연초과수익</span>
      <span class="hero-kpi-val ${clsSign(avgAlphaAct)}">${fmtPct(avgAlphaAct, 1)}/yr</span>
    </div>
    <div class="hero-kpi">
      <span class="hero-kpi-label">미학습 OOS 평균 알파</span>
      <span class="hero-kpi-val ${clsSign(avgOosAlpha)}">${fmtPct(avgOosAlpha, 1)}/yr</span>
    </div>
    <div class="hero-kpi">
      <span class="hero-kpi-label">US+UK 통합 포트폴리오</span>
      <span class="hero-kpi-val">${master ? fmtPct(master.cagr_pct, 1) : "—"}</span>
    </div>
  `;
}

function renderCommandCards() {
  const { meta, assets } = STATE.snapshot;
  const usWrap = document.getElementById("cards-us");
  const ukWrap = document.getElementById("cards-uk");
  usWrap.innerHTML = "";
  ukWrap.innerHTML = "";

  meta.asset_order.forEach((key) => {
    const a = assets[key];
    const spec = a.spec;
    const sig = a.live_signal;
    const ind = sig.indicators;
    const am = a.actual_backtest.metrics;
    const ml = a.ml_report;

    const card = document.createElement("div");
    card.className = "card signal-card";
    card.style.setProperty("--card-accent", spec.color);
    card.innerHTML = `
      <div class="sc-top">
        <div>
          <div class="sc-ticker">
            <span>${spec.ticker}</span>
            <span class="lev-tag">${spec.leverage.toFixed(0)}x · ${spec.exchange}</span>
          </div>
          <div class="sc-name">${spec.display_name} · 기초자산 ${spec.underlying}</div>
        </div>
        <div class="sc-price-box">
          <div class="sc-price">$${fmtNum(sig.close, 2)}</div>
          <div class="sc-chg ${clsSign(sig.day_change_pct)}">${fmtPct(sig.day_change_pct, 2)}</div>
        </div>
      </div>

      <div class="sc-action-row">
        <span class="action-pill sev-${sig.action_severity}">${sig.action_badge}</span>
        <span class="regime-pill">${REGIME_KR[sig.regime] || sig.regime}</span>
      </div>

      <div class="weight-bar-wrap">
        <div class="weight-bar-labels">
          <span>목표 투자비중 <strong class="mono">${sig.target_weight_pct.toFixed(0)}%</strong></span>
          <span class="muted">안전현금(BIL) <strong class="mono">${sig.cash_weight_pct.toFixed(0)}%</strong></span>
        </div>
        <div class="weight-bar-track">
          <div class="weight-bar-fill" style="width:${sig.target_weight_pct}%; background: linear-gradient(90deg, ${spec.color}, #34d399);"></div>
        </div>
      </div>

      <div class="sc-metrics-mini">
        <div class="mini-box">
          <span>AI 안전확률 (${ml.model_status})</span>
          <strong class="${sig.ai_win_prob_pct >= 55 ? "pos" : sig.ai_win_prob_pct <= 45 ? "neg" : ""}">${sig.ai_win_prob_pct.toFixed(1)}%</strong>
        </div>
        <div class="mini-box">
          <span>기초 200MA 괴리</span>
          <strong class="${clsSign(ind.u_dist_sma200_pct)}">${fmtPct(ind.u_dist_sma200_pct, 1)}</strong>
        </div>
        <div class="mini-box">
          <span>20일 변동성 / Z</span>
          <strong>${ind.u_vol20_ann.toFixed(0)}% / ${ind.u_price_z20 >= 0 ? "+" : ""}${ind.u_price_z20.toFixed(1)}</strong>
        </div>
        <div class="mini-box">
          <span>트레일링 스탑</span>
          <strong>${sig.stop_price ? `$${fmtNum(sig.stop_price, 2)}` : "현금대기"}</strong>
        </div>
      </div>

      <div class="sc-reason">${sig.reason}</div>
      ${sig.committee ? `
      <div class="sc-committee">
        <div class="sc-comm-head">
          <span>🏛️ AI 투자위원회 · ${sig.committee.stance_kr}</span>
          <strong class="mono">확신도 ${sig.committee.conviction_score}/100</strong>
        </div>
        <div class="sc-comm-line"><span class="pos">Bull</span> ${sig.committee.bull_case}</div>
        <div class="sc-comm-line"><span class="neg">Bear</span> ${sig.committee.bear_case}</div>
      </div>` : ""}

      <div class="sc-perf-foot">
        <span>실거래 CAGR <strong class="mono pos">${fmtPct(am.cagr_pct, 1)}</strong> vs B&amp;H <strong class="mono ${clsSign(am.bh_cagr_pct)}">${fmtPct(am.bh_cagr_pct, 1)}</strong></span>
        <span>MDD <strong class="mono">${fmtPct(am.mdd_pct, 1, false)}</strong> vs ${fmtPct(am.bh_mdd_pct, 1, false)}</span>
      </div>
    `;

    card.addEventListener("click", () => {
      STATE.studioAsset = key;
      document.querySelector('.tab-btn[data-tab="studio"]').click();
    });

    (spec.market === "US" ? usWrap : ukWrap).appendChild(card);
  });
}

function renderBenchmarks() {
  const b = STATE.snapshot.benchmarks;
  document.getElementById("benchmark-card").style.display = b ? "" : "none";
  if (!b) return;

  const live = STATE.snapshot.forward_live.tqqq_benchmarks;
  const badge = document.getElementById("bench-badge");
  if (live) {
    const lead = live.champion_pct - live.sma200_pct;
    badge.textContent = `실시간 ${live.graded_days}일 · 200일선 대비 ${fmtPct(lead, 2)}p`;
  } else {
    badge.textContent = "실시간 채점 대기 중";
  }
  document.getElementById("bench-live-head").textContent = live ? `실시간 누적 (${live.since}~)` : "실시간 누적";
  document.getElementById("bench-desc").textContent =
    `세 전략 모두 같은 기간으로 비교 · OOS ${b.oos.start_date}~ · 전체 ${b.full.start_date}~ · ` +
    "OOS는 챔피언을 고를 때 이미 본 구간이라 챔피언에 유리하고, 실시간은 몇 달치로는 우열을 가리기 어렵습니다.";

  const champW = STATE.snapshot.assets.TQQQ.live_signal.target_weight_pct;
  const rows = [
    ["champion", "TQQQ 챔피언 (AI 전략)", `TQQQ ${champW.toFixed(0)}%`],
    ["sma200", "TQQQ 200일선 (QQQ가 200일선 위일 때만 보유)", b.sma200_position === "TQQQ" ? "TQQQ 100%" : "현금 (BIL)"],
    ["qqq", "QQQ 보유 (1배)", "QQQ 100%"],
  ];
  document.querySelector("#bench-table tbody").innerHTML = rows
    .map(([key, name, position]) => {
      const oos = b.oos[key];
      const full = b.full[key];
      const liveCell = live
        ? `<td class="num ${clsSign(live[`${key}_pct`])}"><strong>${fmtPct(live[`${key}_pct`], 2)}</strong></td>`
        : `<td class="num muted">—</td>`;
      return `<tr>
        <td><strong>${name}</strong></td>
        <td>${position}</td>
        ${liveCell}
        <td class="num ${clsSign(oos.cagr_pct)}"><strong>${fmtPct(oos.cagr_pct, 1)}</strong></td>
        <td class="num neg">${fmtPct(oos.mdd_pct, 1, false)}</td>
        <td class="num">${oos.sharpe.toFixed(2)}</td>
        <td class="num ${clsSign(full.cagr_pct)}">${fmtPct(full.cagr_pct, 1)}</td>
        <td class="num neg">${fmtPct(full.mdd_pct, 1, false)}</td>
      </tr>`;
    })
    .join("");
}

function renderScorecard() {
  const { meta, assets } = STATE.snapshot;
  const tbody = document.querySelector("#scorecard-table tbody");
  tbody.innerHTML = "";

  meta.asset_order.forEach((key) => {
    const a = assets[key];
    const spec = a.spec;
    const ev = a.evolution;
    let m, spanTxt;
    if (STATE.scorecardMode === "actual") {
      m = a.actual_backtest.metrics;
      spanTxt = `${a.actual_backtest.start_date} ~ ${a.actual_backtest.end_date}`;
    } else if (STATE.scorecardMode === "extended") {
      m = a.extended_backtest.metrics;
      spanTxt = `${a.extended_backtest.start_date} ~ ${a.extended_backtest.end_date}`;
    } else {
      m = ev.champion_oos_metrics;
      spanTxt = `${ev.oos_split_date} ~ ${a.extended_backtest.end_date}`;
    }

    const vCls = ev.promotion_verdict === "PROMOTED" ? "v-promoted" : ev.promotion_verdict === "KEPT_CHAMPION" ? "v-kept" : "v-rejected";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong class="mono" style="color:${spec.color}">${spec.ticker}</strong><div class="muted-sm">${spec.short_label}</div></td>
      <td class="mono">${spec.market} · ${spec.leverage.toFixed(0)}x</td>
      <td class="mono muted">${spanTxt}</td>
      <td class="num ${clsSign(m.cagr_pct)}"><strong>${fmtPct(m.cagr_pct, 1)}</strong></td>
      <td class="num ${clsSign(m.bh_cagr_pct)}">${fmtPct(m.bh_cagr_pct, 1)}</td>
      <td class="num ${clsSign(m.alpha_cagr_pct)}"><strong>${fmtPct(m.alpha_cagr_pct, 1)}p</strong></td>
      <td class="num">${fmtPct(m.mdd_pct, 1, false)}</td>
      <td class="num muted">${fmtPct(m.bh_mdd_pct, 1, false)}</td>
      <td class="num">${m.sharpe.toFixed(2)}</td>
      <td class="num"><strong>${m.calmar.toFixed(2)}</strong></td>
      <td class="num">${m.win_rate_pct.toFixed(0)}% / ${m.profit_factor.toFixed(2)}</td>
      <td><span class="badge-pill ${vCls}">${ev.promotion_verdict}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function buildAssetPills() {
  const { meta, assets, portfolios } = STATE.snapshot;

  const studioWrap = document.getElementById("studio-asset-pills");
  const evoWrap = document.getElementById("evo-asset-pills");
  studioWrap.innerHTML = "";
  evoWrap.innerHTML = "";

  meta.asset_order.forEach((key) => {
    const spec = assets[key].spec;
    [
      [studioWrap, () => { STATE.studioAsset = key; renderStudio(); }, () => STATE.studioAsset === key],
      [evoWrap, () => { STATE.evoAsset = key; renderEvolution(); }, () => STATE.evoAsset === key],
    ].forEach(([wrap, onClick, isActive]) => {
      const btn = document.createElement("button");
      btn.className = `asset-pill ${isActive() ? "is-active" : ""}`;
      btn.dataset.key = key;
      btn.textContent = `${spec.ticker} (${spec.leverage.toFixed(0)}x ${spec.market})`;
      btn.addEventListener("click", onClick);
      wrap.appendChild(btn);
    });
  });

  const portWrap = document.getElementById("port-selector-pills");
  portWrap.innerHTML = "";
  const portLabels = {
    master_us_uk: "🌐 US+UK 통합 5종목",
    all_weather_macro: "🌍 올웨더 매크로 (Tech75+금25)",
    us_core: "🇺🇸 미국장 3x (TQQQ+SOXL)",
    uk_turbo_actual: "🇬🇧 영국장 실거래 (LSE)",
    uk_turbo_extended: "🇬🇧 영국장 16년 확장",
  };
  Object.keys(portLabels).forEach((pk) => {
    if (!portfolios[pk]) return;
    const btn = document.createElement("button");
    btn.className = `asset-pill ${STATE.portKey === pk ? "is-active" : ""}`;
    btn.dataset.key = pk;
    btn.textContent = portLabels[pk];
    btn.addEventListener("click", () => {
      STATE.portKey = pk;
      renderPortfolio();
    });
    portWrap.appendChild(btn);
  });
}

function sliceSeriesByWindow(series, win) {
  if (!win || win === "ALL" || !series.dates || series.dates.length < 3) return series;
  const daysMap = { "1M": 31, "3M": 92, "6M": 183, "1Y": 365, "3Y": 1096 };
  const lookbackDays = daysMap[win];
  if (!lookbackDays) return series;
  const endTs = new Date(series.dates[series.dates.length - 1]).getTime();
  const cutoffTs = endTs - lookbackDays * 86400000;
  let startIdx = series.dates.findIndex((d) => new Date(d).getTime() >= cutoffTs);
  if (startIdx < 0) startIdx = 0;
  if (startIdx >= series.dates.length - 2) startIdx = Math.max(0, series.dates.length - 5);

  const reb = (arr) => {
    const sl = arr.slice(startIdx);
    const base = sl[0] > 1e-9 ? sl[0] : 1.0;
    return sl.map((v) => +(v / base).toFixed(4));
  };
  return {
    dates: series.dates.slice(startIdx),
    price: series.price.slice(startIdx),
    strategy: reb(series.strategy),
    buy_and_hold: reb(series.buy_and_hold),
    pure_cash: reb(series.pure_cash),
    underlying: reb(series.underlying),
    drawdown: series.drawdown.slice(startIdx),
    bh_drawdown: series.bh_drawdown.slice(startIdx),
    weight: series.weight.slice(startIdx),
  };
}

function renderTriggerAudit(audit) {
  const banner = document.getElementById("top-trigger-banner");
  const tbody = document.querySelector("#trigger-audit-table tbody");
  if (!tbody) return;
  tbody.innerHTML = "";
  const rows = audit?.entry_triggers || [];
  if (!rows.length) {
    if (banner) banner.textContent = "종료 거래 집계 대기";
    tbody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center;padding:14px;">집계 가능한 종료 거래가 없습니다.</td></tr>`;
    return;
  }
  const top = audit.top_trusted_trigger;
  if (banner && top) {
    banner.textContent = `🏆 최고 신뢰: ${top.tag} (승률 ${top.win_rate_pct.toFixed(0)}% · 손익비 ${top.payoff_ratio.toFixed(2)} · 기대값 ${fmtPct(top.expectancy_pct, 1)})`;
  }
  const tierMap = {
    HIGH_TRUST: ["⭐ HIGH TRUST", "v-promoted"],
    WATCH: ["⚠️ WATCH", "v-rejected"],
    NEUTRAL: ["NEUTRAL", "v-kept"],
  };
  rows.forEach((r) => {
    const [tLbl, tCls] = tierMap[r.trust_tier] || tierMap.NEUTRAL;
    const recTxt = r.recent_180d_count > 0 && r.recent_180d_win_rate_pct !== null
      ? `${r.recent_180d_win_rate_pct.toFixed(0)}% (${r.recent_180d_count}건)`
      : "—";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono"><strong>${r.tag}</strong></td>
      <td class="num">${r.count}</td>
      <td class="num ${r.win_rate_pct >= 50 ? "pos" : "neg"}">${r.win_rate_pct.toFixed(1)}%</td>
      <td class="num pos">${fmtPct(r.avg_win_pct, 1)}</td>
      <td class="num neg">${fmtPct(r.avg_loss_pct, 1)}</td>
      <td class="num"><strong>${r.payoff_ratio.toFixed(2)}</strong></td>
      <td class="num ${clsSign(r.expectancy_pct)}"><strong>${fmtPct(r.expectancy_pct, 1)}</strong></td>
      <td class="num">${r.avg_hold_days.toFixed(0)}일</td>
      <td class="num muted">${recTxt}</td>
      <td><span class="badge-pill ${tCls}">${tLbl}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

const UK_OPEN_QUALITY_NOTE =
  "⚠️ 영국 시가 품질 안내: QQQ5.L(2022-12~2024-08)과 SMH3.L(2021-12~2024-04)은 런던 체결가가 아닌 평가액으로 보이는 날이 많습니다. 2025년 이후 성과를 우선해서 보세요.";

function renderStudio() {
  const a = STATE.snapshot.assets[STATE.studioAsset];
  const spec = a.spec;
  const bt = STATE.studioPeriod === "actual" ? a.actual_backtest : a.extended_backtest;
  const m = bt.metrics;
  const s = sliceSeriesByWindow(bt.series, STATE.studioWindow);

  document.querySelectorAll("#studio-asset-pills .asset-pill").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.key === STATE.studioAsset);
  });

  const ukNoteEl = document.getElementById("studio-uk-note");
  if (ukNoteEl) {
    const showUkNote = STATE.studioAsset === "QQQ5_L" || STATE.studioAsset === "SMH3_L";
    ukNoteEl.style.display = showUkNote ? "block" : "none";
    ukNoteEl.textContent = showUkNote ? UK_OPEN_QUALITY_NOTE : "";
  }

  const winStart = s.dates[0] || bt.start_date;
  const winEnd = s.dates[s.dates.length - 1] || bt.end_date;
  document.getElementById("eq-chart-title").textContent =
    `${spec.ticker} (${spec.display_name}) 누적 수익률 [${STATE.studioWindow}] — ${winStart} ~ ${winEnd}`;

  document.getElementById("studio-kpi-strip").innerHTML = `
    <div class="kpi-box">
      <span class="k-lbl">AI 전략 연복리 (CAGR)</span>
      <span class="k-val ${clsSign(m.cagr_pct)}">${fmtPct(m.cagr_pct, 1)}</span>
      <span class="k-sub">0% 순수현금: ${fmtPct(m.pure_cash_cagr_pct, 1)}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">단순보유 (B&amp;H) CAGR</span>
      <span class="k-val ${clsSign(m.bh_cagr_pct)}">${fmtPct(m.bh_cagr_pct, 1)}</span>
      <span class="k-sub">초과수익: <strong class="${clsSign(m.alpha_cagr_pct)}">${fmtPct(m.alpha_cagr_pct, 1)}p/yr</strong></span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">최대 낙폭 (MDD)</span>
      <span class="k-val">${fmtPct(m.mdd_pct, 1, false)}</span>
      <span class="k-sub">B&amp;H ${fmtPct(m.bh_mdd_pct, 1, false)} (${fmtPct(m.mdd_reduction_pct, 1)}p 방어)</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">Sharpe / Calmar</span>
      <span class="k-val">${m.sharpe.toFixed(2)} / ${m.calmar.toFixed(2)}</span>
      <span class="k-sub">B&amp;H Calmar: ${m.bh_calmar.toFixed(2)}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">승률 / 손익비(PF)</span>
      <span class="k-val">${m.win_rate_pct.toFixed(1)}% / ${m.profit_factor.toFixed(2)}</span>
      <span class="k-sub">평균익 ${fmtPct(m.avg_win_pct, 1)} · 손 ${fmtPct(m.avg_loss_pct, 1)}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">시장노출 / 연회전율</span>
      <span class="k-val">${m.exposure_pct.toFixed(1)}%</span>
      <span class="k-sub">거래 ${m.trades_per_year.toFixed(1)}회/년 · 비용 ${m.total_cost_drag_pct.toFixed(1)}%</span>
    </div>
  `;

  // Chart 1: Equity Curve
  destroyChart("equity");
  STATE.charts.equity = new Chart(document.getElementById("chart-equity"), {
    type: "line",
    data: {
      labels: s.dates,
      datasets: [
        {
          label: `AI 진화 전략 (BIL 현금파킹)`,
          data: s.strategy,
          borderColor: spec.color,
          backgroundColor: `${spec.color}20`,
          borderWidth: 2.4,
          pointRadius: 0,
          fill: true,
          tension: 0.15,
        },
        {
          label: `AI 진화 전략 (0% 순수현금)`,
          data: s.pure_cash,
          borderColor: "#34d399",
          borderWidth: 1.5,
          borderDash: [4, 3],
          pointRadius: 0,
          tension: 0.15,
        },
        {
          label: `단순 보유 (Buy & Hold)`,
          data: s.buy_and_hold,
          borderColor: "#94a3b8",
          borderWidth: 1.6,
          pointRadius: 0,
          tension: 0.15,
        },
        {
          label: `1x 기초자산 (${spec.underlying})`,
          data: s.underlying,
          borderColor: "rgba(251, 191, 36, 0.55)",
          borderWidth: 1.2,
          borderDash: [2, 3],
          pointRadius: 0,
          tension: 0.15,
        },
      ],
    },
    options: baseChartOptions({
      yScale: STATE.studioScale,
      yPrefix: "$",
    }),
  });

  // Chart 2: Price + Buy/Sell Artistic Markers + Weight Area
  destroyChart("markers");
  const dateIndexMap = new Map(s.dates.map((d, idx) => [d, idx]));
  const buyPts = new Array(s.dates.length).fill(null);
  const sellPts = new Array(s.dates.length).fill(null);
  const trimPts = new Array(s.dates.length).fill(null);

  (bt.markers || []).forEach((mk) => {
    if (mk.date < winStart || mk.date > winEnd) return;
    let idx = dateIndexMap.get(mk.date);
    if (idx === undefined) {
      idx = s.dates.findIndex((d) => d >= mk.date);
      if (idx === -1) idx = s.dates.length - 1;
    }
    if (mk.side === "BUY" || mk.side === "SCALE_IN") buyPts[idx] = s.price[idx];
    else if (mk.side === "SELL") sellPts[idx] = s.price[idx];
    else if (mk.side === "PARTIAL_SELL") trimPts[idx] = s.price[idx];
  });

  STATE.charts.markers = new Chart(document.getElementById("chart-markers"), {
    type: "line",
    data: {
      labels: s.dates,
      datasets: [
        {
          label: `${spec.ticker} 주가`,
          data: s.price,
          borderColor: "#e2e8f0",
          borderWidth: 1.6,
          pointRadius: 0,
          yAxisID: "y",
        },
        {
          label: "매수 / 진입 (▲)",
          data: buyPts,
          showLine: false,
          pointStyle: "triangle",
          pointRadius: 6,
          pointBackgroundColor: "#34d399",
          pointBorderColor: "#064e3b",
          yAxisID: "y",
        },
        {
          label: "과열 분할익절 (◆)",
          data: trimPts,
          showLine: false,
          pointStyle: "rectRot",
          pointRadius: 5,
          pointBackgroundColor: "#fbbf24",
          pointBorderColor: "#78350f",
          yAxisID: "y",
        },
        {
          label: "전량 매도·방어 (▼)",
          data: sellPts,
          showLine: false,
          pointStyle: "triangle",
          rotation: 180,
          pointRadius: 6,
          pointBackgroundColor: "#fb7185",
          pointBorderColor: "#881337",
          yAxisID: "y",
        },
        {
          label: "목표 비중 (%)",
          data: s.weight,
          borderColor: "rgba(56, 189, 248, 0.35)",
          backgroundColor: "rgba(56, 189, 248, 0.14)",
          borderWidth: 1,
          pointRadius: 0,
          fill: true,
          stepped: true,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#64748b", maxTicksLimit: 8 }, grid: { color: "rgba(148,163,184,0.06)" } },
        y: {
          type: STATE.studioScale,
          position: "left",
          ticks: { color: "#94a3b8", callback: (v) => `$${Number(v).toFixed(v < 5 ? 2 : 0)}` },
          grid: { color: "rgba(148,163,184,0.08)" },
        },
        y1: {
          position: "right",
          min: 0,
          max: 115,
          ticks: { color: "#38bdf8", callback: (v) => `${v}%` },
          grid: { drawOnChartArea: false },
        },
      },
    },
  });

  // Chart 3: Drawdown
  destroyChart("drawdown");
  STATE.charts.drawdown = new Chart(document.getElementById("chart-drawdown"), {
    type: "line",
    data: {
      labels: s.dates,
      datasets: [
        {
          label: "AI 전략 Drawdown (%)",
          data: s.drawdown,
          borderColor: "#34d399",
          backgroundColor: "rgba(52, 211, 153, 0.16)",
          borderWidth: 1.8,
          pointRadius: 0,
          fill: true,
        },
        {
          label: "단순보유 Drawdown (%)",
          data: s.bh_drawdown,
          borderColor: "#fb7185",
          backgroundColor: "rgba(251, 113, 133, 0.10)",
          borderWidth: 1.4,
          pointRadius: 0,
          fill: true,
        },
      ],
    },
    options: baseChartOptions({ yScale: "linear", ySuffix: "%" }),
  });

  // Stress Breakdown Table
  const stBody = document.querySelector("#stress-table tbody");
  stBody.innerHTML = "";
  (bt.stress_breakdown || []).forEach((st) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${st.label}</strong><div class="muted-sm mono">${st.start} ~ ${st.end}</div></td>
      <td class="num ${clsSign(st.strategy_return_pct)}"><strong>${fmtPct(st.strategy_return_pct, 1)}</strong></td>
      <td class="num ${clsSign(st.bh_return_pct)}">${fmtPct(st.bh_return_pct, 1)}</td>
      <td class="num ${clsSign(st.alpha_pct)}"><strong>${fmtPct(st.alpha_pct, 1)}p</strong></td>
      <td class="num">${fmtPct(st.strategy_mdd_pct, 1, false)}</td>
      <td class="num muted">${fmtPct(st.bh_mdd_pct, 1, false)}</td>
      <td class="num">${st.avg_exposure_pct.toFixed(0)}%</td>
    `;
    stBody.appendChild(tr);
  });

  renderTriggerAudit(bt.trigger_audit);
  renderTradesTable();
}

function renderTradesTable() {
  const a = STATE.snapshot.assets[STATE.studioAsset];
  const bt = STATE.studioPeriod === "actual" ? a.actual_backtest : a.extended_backtest;
  const tbody = document.querySelector("#trades-table tbody");
  tbody.innerHTML = "";

  const rows = (bt.trades || []).filter((t) => STATE.tradeFilter === "ALL" || t.side === STATE.tradeFilter);
  rows.forEach((t) => {
    const sideBadge =
      t.side === "BUY" ? "sev-buy" :
      t.side === "SCALE_IN" ? "sev-hold" :
      t.side === "PARTIAL_SELL" ? "sev-trim" : "sev-sell";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${t.date}</td>
      <td><span class="badge-pill ${sideBadge}">${t.side}</span></td>
      <td class="mono muted">${t.tag}</td>
      <td class="num">$${fmtNum(t.price, 2)}</td>
      <td class="num">${t.prev_weight.toFixed(0)}% → <strong>${t.new_weight.toFixed(0)}%</strong></td>
      <td class="num ${t.pnl_pct !== null ? clsSign(t.pnl_pct) : "muted"}">${t.pnl_pct !== null ? fmtPct(t.pnl_pct, 1) : "—"}</td>
      <td>${t.reason}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderEvolution() {
  const a = STATE.snapshot.assets[STATE.evoAsset];
  const ev = a.evolution;
  const ml = a.ml_report;
  const cm = ev.champion_oos_metrics;
  const chm = ev.challenger_oos_metrics;
  const bhm = ev.bh_oos_metrics;

  document.querySelectorAll("#evo-asset-pills .asset-pill").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.key === STATE.evoAsset);
  });

  const vCls = ev.promotion_verdict === "PROMOTED" ? "v-promoted" : ev.promotion_verdict === "KEPT_CHAMPION" ? "v-kept" : "v-rejected";
  const vBadge = document.getElementById("evo-verdict-badge");
  vBadge.className = `badge-pill ${vCls}`;
  vBadge.textContent = `Champion v${ev.champion_version || 1} · ${ev.promotion_verdict}`;

  document.getElementById("evo-summary-grid").innerHTML = `
    <div class="card panel-block">
      <div class="muted-sm">Champion OOS 성과 (${ev.oos_split_date}~)</div>
      <div class="mono pos" style="font-size:1.35rem;font-weight:700;margin:6px 0">${fmtPct(cm.cagr_pct, 1)} CAGR</div>
      <div class="muted-sm mono">MDD ${fmtPct(cm.mdd_pct, 1, false)} · Sharpe ${cm.sharpe.toFixed(2)} · Calmar ${cm.calmar.toFixed(2)}</div>
    </div>
    <div class="card panel-block">
      <div class="muted-sm">Challenger OOS 성과 vs 단순보유</div>
      <div class="mono" style="font-size:1.35rem;font-weight:700;margin:6px 0">${fmtPct(chm.cagr_pct, 1)} <span class="muted" style="font-size:0.9rem">vs B&amp;H ${fmtPct(bhm.cagr_pct, 1)}</span></div>
      <div class="muted-sm mono">Challenger MDD ${fmtPct(chm.mdd_pct, 1, false)} vs B&amp;H ${fmtPct(bhm.mdd_pct, 1, false)}</div>
    </div>
    <div class="card panel-block">
      <div class="muted-sm">Walk-Forward AI 3종 앙상블 (${ml.model_status})</div>
      ${(() => {
        const hasBss = typeof ml.oos_brier_skill === "number" && Number.isFinite(ml.oos_brier_skill);
        const bssHtml = hasBss
          ? ` · <span class="${ml.oos_brier_skill > 0 ? "pos" : "neg"}">BSS ${ml.oos_brier_skill >= 0 ? "+" : ""}${ml.oos_brier_skill.toFixed(3)}</span>`
          : "";
        const metaBssHtml = typeof ml.meta_oos_brier_skill === "number" && Number.isFinite(ml.meta_oos_brier_skill)
          ? ` · <span class="${ml.meta_oos_brier_skill > 0 ? "pos" : "neg"}">BSS ${ml.meta_oos_brier_skill >= 0 ? "+" : ""}${ml.meta_oos_brier_skill.toFixed(3)}</span>`
          : "";
        const metaLine = typeof ml.meta_oos_auc === "number" && Number.isFinite(ml.meta_oos_auc)
          ? `<div class="muted-sm mono" style="margin-top:4px">Meta-ML (${ml.meta_status || "ACTIVE"}): AUC ${ml.meta_oos_auc.toFixed(3)}${metaBssHtml}</div>`
          : "";
        return `
          <div class="mono" style="font-size:1.25rem;font-weight:700;margin:6px 0">AUC ${ml.oos_auc.toFixed(3)} · Brier ${ml.oos_brier.toFixed(3)}${bssHtml}</div>
          <div class="muted-sm">${ml.status_reason}</div>
          ${metaLine}
        `;
      })()}
    </div>
    <div class="card panel-block">
      <div class="muted-sm">승격 가드레일 판정 사유</div>
      ${(() => {
        const maxPbo = typeof ev.max_pbo === "number" && Number.isFinite(ev.max_pbo) ? ev.max_pbo : 0.2;
        const pboHtml = typeof ev.search_pbo === "number" && Number.isFinite(ev.search_pbo)
          ? `<span class="mono ${ev.search_pbo <= maxPbo ? "pos" : "neg"}">PBO ${(ev.search_pbo * 100).toFixed(0)}% (한도 ≤${(maxPbo * 100).toFixed(0)}%, ${ev.search_pbo <= maxPbo ? "통과" : "초과"})</span>`
          : `<span class="mono muted">PBO 미측정 (구 Champion · 기준 ≤${(maxPbo * 100).toFixed(0)}%)</span>`;
        const smaHtml = typeof ev.beats_sma200 === "boolean"
          ? ` · <span class="mono ${ev.beats_sma200 ? "pos" : "neg"}">200일선 ${ev.beats_sma200 ? "상회" : "미달"}</span>`
          : "";
        return `<div style="font-size:0.78rem;margin-top:6px;">${pboHtml}${smaHtml}</div>`;
      })()}
      <div style="font-size:0.82rem;margin-top:6px;line-height:1.45;color:#cbd5e1">${ev.promotion_reason}</div>
    </div>
  `;

  // Generation curve chart (archive of retired genetic search; hidden when empty for fixed-grid results)
  destroyChart("generation");
  const gc = ev.generation_curve || [];
  const genCanvas = document.getElementById("chart-generation");
  const genEmpty = document.getElementById("generation-empty-note");
  if (gc.length === 0) {
    if (genCanvas) genCanvas.style.display = "none";
    if (genEmpty) genEmpty.style.display = "block";
  } else {
    if (genCanvas) genCanvas.style.display = "block";
    if (genEmpty) genEmpty.style.display = "none";
    STATE.charts.generation = new Chart(genCanvas, {
      type: "line",
      data: {
        labels: gc.map((g) => `Gen ${g.generation}`),
        datasets: [
          {
            label: "과거 유전 진화 최고 적합도 (아카이브)",
            data: gc.map((g) => g.best_fitness),
            borderColor: "#38bdf8",
            backgroundColor: "rgba(56, 189, 248, 0.15)",
            borderWidth: 2.2,
            fill: true,
            tension: 0.25,
          },
          {
            label: "과거 세대 중앙값 (아카이브)",
            data: gc.map((g) => g.median_fitness),
            borderColor: "#818cf8",
            borderWidth: 1.6,
            borderDash: [4, 3],
            tension: 0.25,
          },
        ],
      },
      options: baseChartOptions({ yScale: "linear" }),
    });
  }

  // Feature Importance horizontal bar
  destroyChart("features");
  const imps = (ml.feature_importances || []).slice(0, 10);
  STATE.charts.features = new Chart(document.getElementById("chart-features"), {
    type: "bar",
    data: {
      labels: imps.map((f) => f.label),
      datasets: [
        {
          label: "기여 가중치 (+안전 / -위험)",
          data: imps.map((f) => f.weight),
          backgroundColor: imps.map((f) => (f.weight >= 0 ? "rgba(52, 211, 153, 0.7)" : "rgba(251, 113, 133, 0.7)")),
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
        y: { ticks: { color: "#e2e8f0", font: { size: 11 } }, grid: { display: false } },
      },
    },
  });

  // Genome DNA grid
  const dnaGrid = document.getElementById("genome-dna-grid");
  dnaGrid.innerHTML = "";
  const dipCap = a.spec.dip_weight_cap ?? 1;
  Object.entries(ev.champion_genome || {}).forEach(([k, raw]) => {
    const v = k === "dip_alloc" ? Math.min(raw, dipCap) : raw;
    const div = document.createElement("div");
    div.className = "dna-item";
    div.innerHTML = `<span>${GENOME_LABELS[k] || k}</span><strong>${typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(2)) : v}</strong>`;
    dnaGrid.appendChild(div);
  });

  // ML Top Drivers
  const drvWrap = document.getElementById("ml-drivers-list");
  drvWrap.innerHTML = "";
  (ml.latest_top_drivers || []).forEach((d) => {
    const row = document.createElement("div");
    row.className = "driver-row";
    row.innerHTML = `
      <span>${d.label} <span class="mono muted">(${d.value})</span></span>
      <strong class="mono ${d.direction === "bullish" ? "pos" : "neg"}">${d.direction === "bullish" ? "▲ 안전/강세" : "▼ 위험/경계"} (${d.contribution >= 0 ? "+" : ""}${d.contribution})</strong>
    `;
    drvWrap.appendChild(row);
  });

  // Evolution history table
  const ehBody = document.querySelector("#evo-history-table tbody");
  ehBody.innerHTML = "";
  (STATE.snapshot.evolution_history || []).forEach((row) => {
    const verdicts = Object.entries(row.verdicts || {}).map(([k, v]) => `${k}:${v[0]}`).join(" · ");
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${row.market_date}</td>
      <td class="mono">${row.mode}</td>
      <td class="num pos">${fmtPct(row.avg_oos_cagr_pct, 1)}</td>
      <td class="num ${clsSign(row.avg_bh_oos_cagr_pct)}">${fmtPct(row.avg_bh_oos_cagr_pct, 1)}</td>
      <td class="num">${fmtPct(row.avg_oos_mdd_pct, 1, false)}</td>
      <td class="mono muted">${verdicts}</td>
    `;
    ehBody.appendChild(tr);
  });
}

function renderResearchLab() {
  const lab = STATE.snapshot.research_lab;
  const { meta, assets } = STATE.snapshot;
  const kpiWrap = document.getElementById("rlab-kpi-strip");
  const armBody = document.querySelector("#rlab-arm-table tbody");
  const promoBody = document.querySelector("#rlab-promos-table tbody");
  const assetBody = document.querySelector("#rlab-asset-table tbody");
  const badge = document.getElementById("rlab-mode-badge");
  const desc = document.getElementById("rlab-clock-desc");
  if (!lab || !kpiWrap || !armBody) return;

  const clk = lab.market_clock || {};
  const isMarketOpen = Boolean(clk.uk_open || clk.us_open) || clk.mode === "TRADE_ONLY";
  if (badge) {
    badge.className = `badge-pill ${isMarketOpen ? "v-kept" : "v-promoted"}`;
    badge.textContent = isMarketOpen ? "🟢 장중" : "🟣 장외";
  }
  if (desc && clk.reason) {
    desc.textContent = [clk.reason, clk.kst_iso, clk.next_transition_hint].filter(Boolean).join(" · ");
  }

  const arms = lab.arm_leaderboard || [];
  const promos = lab.promotions_log || [];
  const topPromo = promos.length
    ? promos.reduce((best, p) => (Number(p.oos_calmar || 0) > Number(best.oos_calmar || 0) ? p : best), promos[0])
    : null;

  kpiWrap.innerHTML = `
    <div class="kpi-box">
      <span class="k-lbl">누적 연구 실험 (아카이브)</span>
      <span class="k-val">${lab.total_rounds || 0}건</span>
      <span class="k-sub">고유 유전자 ${lab.unique_genomes_tested || 0}종 검증 완료</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">과거 연구 승격 이력</span>
      <span class="k-val pos">${lab.total_promotions || 0}회</span>
      <span class="k-sub">구 기준(종가체결) 기록 · 현행 PBO·200일선 미검증</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">최고 OOS 돌파 성과</span>
      <span class="k-val pos">${topPromo ? `${topPromo.asset_key} ${fmtPct(topPromo.oos_cagr_pct, 1)}` : "탐색 중"}</span>
      <span class="k-sub">${topPromo ? `Calmar ${Number(topPromo.oos_calmar).toFixed(3)} (Δ+${Number(topPromo.oos_calmar_delta).toFixed(3)})` : "첫 승격 대기"}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">현행 탐색 방식</span>
      <span class="k-val" style="font-size:0.95rem">27조합 고정 격자</span>
      <span class="k-sub">반도체 18조합 · 학습 Sharpe 선택 · 유전/UCB1 폐기</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">자동 승격</span>
      <span class="k-val" style="font-size:0.95rem">중단 · 수동 실행만</span>
      <span class="k-sub">OOS 반복 조회 편향 방지 · 현행 관문 PBO ≤ 20% &amp; 200일선</span>
    </div>
  `;

  // Chart 1: Retired UCB1 Arm Archive Bar Chart
  destroyChart("rlabArms");
  const armCanvas = document.getElementById("chart-rlab-arms");
  if (armCanvas && arms.length) {
    STATE.charts.rlabArms = new Chart(armCanvas, {
      type: "bar",
      data: {
        labels: arms.map((a) => `${a.label} (${a.trials}회)`),
        datasets: [
          {
            label: "과거 UCB1 기록 점수 (아카이브)",
            data: arms.map((a) => a.ucb_score),
            backgroundColor: arms.map((a) => (a.promotions > 0 ? "rgba(52, 211, 153, 0.78)" : "rgba(56, 189, 248, 0.65)")),
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
          y: { ticks: { color: "#e2e8f0", font: { size: 11 } }, grid: { display: false } },
        },
      },
    });
  }

  // Chart 2: Chronological OOS Calmar Timeline (with PROMOTED stars)
  destroyChart("rlabTimeline");
  const tlCanvas = document.getElementById("chart-rlab-timeline");
  const chrono = (lab.recent_rounds || []).slice().reverse();
  if (tlCanvas && chrono.length) {
    STATE.charts.rlabTimeline = new Chart(tlCanvas, {
      type: "line",
      data: {
        labels: chrono.map((r, idx) => `#${idx + 1} ${r.asset_key}`),
        datasets: [
          {
            label: "실험 OOS Calmar",
            data: chrono.map((r) => Number(r.oos_calmar || 0)),
            borderColor: "#38bdf8",
            backgroundColor: "rgba(56, 189, 248, 0.14)",
            borderWidth: 1.8,
            pointRadius: 3.5,
            pointBackgroundColor: chrono.map((r) =>
              r.verdict === "PROMOTED" ? "#34d399" : r.verdict === "REJECTED_GUARDRAIL" ? "#fb7185" : "#94a3b8"
            ),
            fill: true,
            tension: 0.2,
          },
          {
            label: "🏆 신규 Champion 승격 (PROMOTED)",
            data: chrono.map((r) => (r.verdict === "PROMOTED" ? Number(r.oos_calmar || 0) : null)),
            showLine: false,
            pointStyle: "star",
            pointRadius: 9,
            pointBackgroundColor: "#34d399",
            pointBorderColor: "#064e3b",
            borderWidth: 2,
          },
        ],
      },
      options: baseChartOptions({ yScale: "linear" }),
    });
  }

  // Promotions Breakthrough Table
  if (promoBody) {
    promoBody.innerHTML = "";
    if (!promos.length) {
      promoBody.innerHTML = `<tr><td colspan="7" class="muted" style="text-align:center;padding:14px;">기록된 승격 이력이 없습니다.</td></tr>`;
    } else {
      promos.forEach((p) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td class="mono muted">${(p.timestamp_utc || "").slice(5, 16).replace("T", " ")}</td>
          <td class="mono"><strong>${p.asset_key}</strong></td>
          <td><strong>${p.arm_label || p.arm}</strong></td>
          <td class="num pos"><strong>${fmtPct(p.oos_cagr_pct, 1)}</strong></td>
          <td class="num pos"><strong>${Number(p.oos_calmar || 0).toFixed(3)}</strong></td>
          <td class="num pos">+${Number(p.oos_calmar_delta || 0).toFixed(3)}</td>
          <td class="mono muted">${p.genome_hash || "—"}</td>
        `;
        promoBody.appendChild(tr);
      });
    }
  }

  // Per-Asset Learning Plan Table
  if (assetBody) {
    assetBody.innerHTML = "";
    const perAsset = lab.per_asset_status || {};
    (meta.asset_order || []).forEach((key) => {
      const a = assets[key];
      const st = perAsset[key] || {};
      const om = a?.evolution?.champion_oos_metrics || {};
      const tr = document.createElement("tr");
      tr.style.cursor = "pointer";
      tr.title = `${a?.spec?.ticker || key} Champion DNA & ML 상세 보기`;
      tr.innerHTML = `
        <td class="mono" style="color:${a?.spec?.color || "#e2e8f0"}"><strong>${a?.spec?.ticker || key}</strong></td>
        <td class="num mono">v${a?.evolution?.champion_version || 1}</td>
        <td class="num pos">${fmtPct(om.cagr_pct, 1)} / ${Number(om.calmar || 0).toFixed(2)}</td>
        <td class="num">${st.trials || 0}회</td>
        <td class="num mono">+${Number(st.deflated_calmar_hurdle || 0.02).toFixed(3)}</td>
        <td><strong>${st.next_arm_label || "—"}</strong> <span class="mono muted">(${Number(st.next_arm_ucb || 0).toFixed(2)})</span></td>
      `;
      tr.addEventListener("click", () => {
        STATE.evoAsset = key;
        STATE.evoSubview = "dna";
        renderUnifiedEvolutionLab();
      });
      assetBody.appendChild(tr);
    });
  }

  // UCB1 Arm Leaderboard Table
  armBody.innerHTML = "";
  arms.forEach((a) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${a.label}</strong><div class="muted-sm mono">${a.arm}</div></td>
      <td class="num">${a.trials}</td>
      <td class="num ${a.hit_rate_pct >= 30 ? "pos" : "muted"}">${a.hit_rate_pct.toFixed(0)}%</td>
      <td class="num ${clsSign(a.avg_oos_calmar_delta)}">${a.avg_oos_calmar_delta >= 0 ? "+" : ""}${a.avg_oos_calmar_delta.toFixed(3)}</td>
      <td class="num pos"><strong>${a.promotions}</strong></td>
      <td class="num mono">${a.ucb_score.toFixed(2)}</td>
    `;
    armBody.appendChild(tr);
  });

  renderResearchRoundsTable();
}

function renderResearchRoundsTable() {
  const lab = STATE.snapshot?.research_lab;
  const rndBody = document.querySelector("#rlab-rounds-table tbody");
  if (!lab || !rndBody) return;

  const aFilt = STATE.rlabAssetFilter || "ALL";
  const vFilt = STATE.rlabVerdictFilter || "ALL";
  const rows = (lab.recent_rounds || []).filter(
    (r) => (aFilt === "ALL" || r.asset_key === aFilt) && (vFilt === "ALL" || r.verdict === vFilt)
  );

  rndBody.innerHTML = "";
  if (!rows.length) {
    rndBody.innerHTML = `<tr><td colspan="9" class="muted" style="text-align:center;padding:14px;">선택한 필터에 해당하는 연구 기록이 없습니다.</td></tr>`;
    return;
  }
  rows.forEach((r) => {
    const vCls = r.verdict === "PROMOTED" ? "v-promoted" : r.verdict === "KEPT_CHAMPION" ? "v-kept" : "v-rejected";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono muted">${(r.timestamp_utc || "").slice(5, 16).replace("T", " ")}</td>
      <td class="mono"><strong>${r.asset_key}</strong></td>
      <td class="mono">${r.arm}</td>
      <td class="num ${clsSign(r.oos_cagr_pct)}">${fmtPct(r.oos_cagr_pct, 1)}</td>
      <td class="num muted">${r.oos_mdd_pct !== undefined ? fmtPct(r.oos_mdd_pct, 1, false) : "—"}</td>
      <td class="num"><strong>${Number(r.oos_calmar || 0).toFixed(3)}</strong></td>
      <td class="num ${clsSign(r.oos_calmar_delta)}">${r.oos_calmar_delta >= 0 ? "+" : ""}${Number(r.oos_calmar_delta || 0).toFixed(3)}</td>
      <td class="num mono muted">+${Number(r.deflated_hurdle || 0.02).toFixed(3)}</td>
      <td><span class="badge-pill ${vCls}">${r.verdict}</span></td>
    `;
    rndBody.appendChild(tr);
  });
}

function renderPortfolio() {
  const port = STATE.snapshot.portfolios[STATE.portKey];
  if (!port) return;
  const m = port.metrics;
  const s = port.series;
  const cap = STATE.simCapital;
  const unit = STATE.simCurrency === "USD" ? "$" : "₩";
  const suf = STATE.simCurrency === "USD" ? "" : "만";

  document.querySelectorAll("#port-selector-pills .asset-pill").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.key === STATE.portKey);
  });

  const finalStrat = cap * s.strategy[s.strategy.length - 1];
  const finalBh = cap * s.buy_and_hold[s.buy_and_hold.length - 1];
  const diffVal = finalStrat - finalBh;

  document.getElementById("port-chart-title").textContent = `${port.name} (${port.start_date} ~ ${port.end_date})`;
  document.getElementById("port-chart-desc").textContent = port.description;

  const portUkEl = document.getElementById("port-uk-note");
  if (portUkEl) {
    const hasUkZeroVol = (port.assets || []).some((k) => k === "QQQ5_L" || k === "SMH3_L");
    portUkEl.style.display = hasUkZeroVol ? "block" : "none";
    portUkEl.textContent = hasUkZeroVol ? UK_OPEN_QUALITY_NOTE : "";
  }

  document.getElementById("port-kpi-strip").innerHTML = `
    <div class="kpi-box">
      <span class="k-lbl">AI 포트폴리오 최종 자산</span>
      <span class="k-val pos">${unit}${fmtNum(finalStrat, 0)}${suf}</span>
      <span class="k-sub">CAGR ${fmtPct(m.cagr_pct, 1)} · 총 ${fmtPct(m.total_return_pct, 0)}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">단순보유 최종 자산</span>
      <span class="k-val">${unit}${fmtNum(finalBh, 0)}${suf}</span>
      <span class="k-sub">CAGR ${fmtPct(m.bh_cagr_pct, 1)}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">AI 초과 수익금 (Alpha)</span>
      <span class="k-val ${clsSign(diffVal)}">${diffVal >= 0 ? "+" : ""}${unit}${fmtNum(diffVal, 0)}${suf}</span>
      <span class="k-sub">연 초과 ${fmtPct(m.alpha_cagr_pct, 1)}p</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">포트폴리오 MDD / Sharpe</span>
      <span class="k-val">${fmtPct(m.mdd_pct, 1, false)}</span>
      <span class="k-sub">Sharpe ${m.sharpe.toFixed(2)} · Calmar ${m.calmar.toFixed(2)}</span>
    </div>
  `;

  destroyChart("portfolio");
  STATE.charts.portfolio = new Chart(document.getElementById("chart-portfolio"), {
    type: "line",
    data: {
      labels: s.dates,
      datasets: [
        {
          label: "AI 로테이션 포트폴리오",
          data: s.strategy.map((v) => +(v * cap).toFixed(2)),
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.16)",
          borderWidth: 2.3,
          pointRadius: 0,
          fill: true,
        },
        {
          label: "동일비중 단순보유 (B&H)",
          data: s.buy_and_hold.map((v) => +(v * cap).toFixed(2)),
          borderColor: "#94a3b8",
          borderWidth: 1.6,
          pointRadius: 0,
        },
      ],
    },
    options: baseChartOptions({ yScale: "logarithmic", yPrefix: unit }),
  });

  // Live allocation breakdown bars
  const allocWrap = document.getElementById("port-alloc-bars");
  allocWrap.innerHTML = "";
  Object.entries(port.latest_allocation_pct || {}).forEach(([k, pct]) => {
    const assetObj = STATE.snapshot.assets[k];
    const label = assetObj
      ? `${assetObj.spec.ticker} (${assetObj.spec.short_label})`
      : k === "GLD_GOLD"
        ? "🥇 금 추세 방어 (GLD · 비상관 매크로)"
        : "💵 안전현금 / 미국 초단기국채 (BIL)";
    const color = assetObj ? assetObj.spec.color : k === "GLD_GOLD" ? "#f59e0b" : "#64748b";
    const amt = (cap * pct) / 100.0;
    const div = document.createElement("div");
    div.className = "alloc-row";
    div.innerHTML = `
      <div class="alloc-head">
        <strong>${label}</strong>
        <span class="mono"><strong>${pct.toFixed(1)}%</strong> (${unit}${fmtNum(amt, 0)}${suf})</span>
      </div>
      <div class="alloc-track">
        <div class="alloc-fill" style="width:${pct}%; background:${color};"></div>
      </div>
    `;
    allocWrap.appendChild(div);
  });

  renderCapitalDial();
  renderInverseLane();
}

function renderCapitalDial() {
  const emptyEl = document.getElementById("dial-empty-note");
  const contentEl = document.getElementById("dial-content");
  const tbody = document.querySelector("#dial-table tbody");
  const subEl = document.getElementById("dial-subtitle");
  if (!emptyEl || !contentEl || !tbody) return;

  const master = (STATE.snapshot.portfolios || {}).master_us_uk || {};
  const dial = master.capital_dial;
  const span = STATE.capitalDialSpan === "full" ? "full" : "oos";
  const rows = dial && Array.isArray(dial[span]) ? dial[span] : [];

  document.querySelectorAll("#dial-span-toggle .seg-btn").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.span === span);
  });

  if (!dial || rows.length === 0) {
    destroyChart("capitalDial");
    emptyEl.style.display = "block";
    contentEl.style.display = "none";
    tbody.innerHTML = "";
    return;
  }

  emptyEl.style.display = "none";
  contentEl.style.display = "";

  if (subEl) {
    const spanTxt = span === "oos"
      ? `OOS 구간 (${dial.oos_since || "—"}~)`
      : `전체 구간 (${master.start_date || "—"} ~ ${master.end_date || "—"})`;
    subEl.textContent = `${spanTxt} · 계좌에서 이 신호에 배정하는 자금 비율(f)과 나머지 안전현금(BIL) 조합 (기본 강조 f=50%)`;
  }

  const cap = STATE.simCapital;
  const unit = STATE.simCurrency === "USD" ? "$" : "₩";
  const suf = STATE.simCurrency === "USD" ? "" : "만";

  // Sort by fraction ascending so curve connects smoothly from low-risk to high-risk
  const sorted = [...rows].sort((a, b) => Number(a.f) - Number(b.f));
  const bench = dial.benchmark_qqq_hold;
  const showBench = span === "oos" && bench && Number.isFinite(Number(bench.cagr_oos)) && Number.isFinite(Number(bench.mdd_oos));

  const points = sorted.map((r) => ({ x: Number(r.mdd), y: Number(r.cagr), f: Number(r.f) }));
  const datasets = [
    {
      label: "투입 비율 곡선 (f%)",
      data: points,
      showLine: true,
      borderColor: "#38bdf8",
      backgroundColor: "rgba(56, 189, 248, 0.25)",
      borderWidth: 2.2,
      tension: 0.15,
      pointRadius: points.map((p) => (p.f === 50 ? 8 : 5)),
      pointHoverRadius: points.map((p) => (p.f === 50 ? 10 : 7)),
      pointBackgroundColor: points.map((p) => (p.f === 50 ? "#f59e0b" : "#38bdf8")),
      pointBorderColor: points.map((p) => (p.f === 50 ? "#fef3c7" : "#0f172a")),
      pointBorderWidth: points.map((p) => (p.f === 50 ? 2.2 : 1.5)),
    },
  ];
  if (showBench) {
    datasets.push({
      label: "QQQ 단순보유 (OOS 기준점)",
      data: [{ x: Number(bench.mdd_oos), y: Number(bench.cagr_oos), f: "QQQ" }],
      showLine: false,
      pointStyle: "rectRot",
      pointRadius: 7,
      pointHoverRadius: 9,
      pointBackgroundColor: "#94a3b8",
      pointBorderColor: "#e2e8f0",
      pointBorderWidth: 1.6,
    });
  }

  const labelPlugin = {
    id: "capitalDialPointLabels",
    afterDatasetsDraw(chart) {
      const { ctx } = chart;
      ctx.save();
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      chart.data.datasets.forEach((ds, di) => {
        const meta = chart.getDatasetMeta(di);
        if (meta.hidden) return;
        meta.data.forEach((el, idx) => {
          const pt = ds.data[idx];
          const text = pt.f === "QQQ" ? "QQQ B&H" : `${pt.f}%`;
          ctx.fillStyle = pt.f === 50 ? "#fbbf24" : pt.f === "QQQ" ? "#cbd5e1" : "#e2e8f0";
          ctx.fillText(text, el.x, el.y - (pt.f === 50 ? 10 : 7));
        });
      });
      ctx.restore();
    },
  };

  destroyChart("capitalDial");
  STATE.charts.capitalDial = new Chart(document.getElementById("chart-capital-dial"), {
    type: "scatter",
    data: { datasets },
    plugins: [labelPlugin],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11 } } },
        tooltip: {
          callbacks: {
            label(ctx) {
              const p = ctx.raw;
              const tag = p.f === "QQQ" ? "QQQ 단순보유" : `투입 비율 ${p.f}%`;
              return `${tag}: CAGR ${fmtPct(p.y, 1)} · MDD ${fmtPct(p.x, 1, false)}`;
            },
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: "최대 낙폭 MDD (%)", color: "#94a3b8", font: { size: 11 } },
          ticks: { color: "#94a3b8", callback: (v) => `${v}%` },
          grid: { color: "rgba(148,163,184,0.08)" },
        },
        y: {
          title: { display: true, text: "연복리 CAGR (%)", color: "#94a3b8", font: { size: 11 } },
          ticks: { color: "#94a3b8", callback: (v) => `${v}%` },
          grid: { color: "rgba(148,163,184,0.08)" },
        },
      },
    },
  });

  // Render table (descending by f so 100% -> 25% reads naturally)
  tbody.innerHTML = "";
  [...rows].sort((a, b) => Number(b.f) - Number(a.f)).forEach((r) => {
    const f = Number(r.f);
    const isDefault = f === 50;
    const allocAmt = (cap * f) / 100.0;
    const tr = document.createElement("tr");
    if (isDefault) tr.className = "dial-row-highlight";
    tr.innerHTML = `
      <td class="mono"><strong>${f}%</strong>${isDefault ? ' <span class="badge-pill v-kept" style="margin-left:4px">기본</span>' : ""}</td>
      <td class="num mono">${unit}${fmtNum(allocAmt, 0)}${suf}</td>
      <td class="num ${clsSign(r.cagr)}"><strong>${fmtPct(Number(r.cagr), 1)}</strong></td>
      <td class="num">${fmtPct(Number(r.mdd), 1, false)}</td>
      <td class="num mono">${Number(r.sharpe).toFixed(2)}</td>
      <td class="num mono">${Number(r.calmar).toFixed(2)}</td>
    `;
    tbody.appendChild(tr);
  });

  if (showBench) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="muted"><strong>QQQ 단순보유</strong> <span class="muted-sm">(OOS 기준)</span></td>
      <td class="num mono muted">${unit}${fmtNum(cap, 0)}${suf}</td>
      <td class="num ${clsSign(bench.cagr_oos)}">${fmtPct(Number(bench.cagr_oos), 1)}</td>
      <td class="num">${fmtPct(Number(bench.mdd_oos), 1, false)}</td>
      <td class="num mono">${Number(bench.sharpe_oos).toFixed(2)}</td>
      <td class="num mono muted">${Number(bench.mdd_oos) < 0 ? (Number(bench.cagr_oos) / Math.abs(Number(bench.mdd_oos))).toFixed(2) : "—"}</td>
    `;
    tbody.appendChild(tr);
  }
}

function renderInverseLane() {
  const inv = STATE.snapshot.inverse_lane;
  const kpiWrap = document.getElementById("inv-kpi-strip");
  const tbody = document.querySelector("#inv-trades-table tbody");
  const badge = document.getElementById("inv-status-badge");
  const ruleEl = document.getElementById("inv-rule-summary");
  if (!kpiWrap || !tbody) return;

  if (!inv || inv.status === "UNAVAILABLE") {
    if (badge) badge.textContent = "UNAVAILABLE";
    kpiWrap.innerHTML = `<div class="kpi-box"><span class="k-lbl">상태</span><span class="k-val muted">데이터 대기</span></div>`;
    tbody.innerHTML = "";
    return;
  }

  const m16 = inv.metrics_16y || {};
  const moos = inv.metrics_oos || {};
  const cr = inv.crisis_returns || {};
  const live = inv.live || {};
  if (ruleEl && inv.rule_summary) ruleEl.textContent = `${inv.rule_summary} · ${inv.sample_note || ""}`;
  if (badge) {
    badge.className = `badge-pill ${inv.status === "CRISIS_HEDGE_READY" ? "v-promoted" : "v-kept"}`;
    badge.textContent = `${inv.status} · 스위치 ${live.switch_on ? "🚨 ON" : "🧊 OFF"}`;
  }

  kpiWrap.innerHTML = `
    <div class="kpi-box">
      <span class="k-lbl">오늘 SQQQ 헷지 비중</span>
      <span class="k-val ${live.target_weight_pct > 0 ? "neg" : ""}">${Number(live.target_weight_pct || 0).toFixed(0)}%</span>
      <span class="k-sub">${live.reason || ""}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">16년 CAGR (BIL / 순수)</span>
      <span class="k-val ${clsSign(m16.bil_cagr_pct)}">${fmtPct(m16.bil_cagr_pct, 2)}</span>
      <span class="k-sub">순수현금 ${fmtPct(m16.pure_cash_cagr_pct, 2)} · 노출 ${Number(m16.exposure_pct || 0).toFixed(1)}%</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">최근 OOS CAGR (BIL / 순수)</span>
      <span class="k-val ${clsSign(moos.bil_cagr_pct)}">${fmtPct(moos.bil_cagr_pct, 2)}</span>
      <span class="k-sub">순수현금 ${fmtPct(moos.pure_cash_cagr_pct, 2)} · MDD ${fmtPct(moos.mdd_pct, 1, false)}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">손익비(Payoff) / 승률</span>
      <span class="k-val pos">${Number(m16.payoff_ratio || 0).toFixed(2)}x</span>
      <span class="k-sub">총 ${m16.trade_count || 0}건 · 승률 ${Number(m16.win_rate_pct || 0).toFixed(1)}%</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">2020 코로나 / 2022 약세장</span>
      <span class="k-val pos">${fmtPct(cr.covid_2020_pct, 1)} / ${fmtPct(cr.bear_2022_pct, 1)}</span>
      <span class="k-sub">폭락장 전용 위기 방어 수익률</span>
    </div>
  `;

  tbody.innerHTML = "";
  const rows = inv.recent_trades || [];
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted" style="text-align:center;padding:14px;">체결 기록 없음</td></tr>`;
    return;
  }
  rows.forEach((t) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${t.entry_date}</td>
      <td class="mono">${t.exit_date}</td>
      <td class="num">$${fmtNum(t.entry_price, 2)}</td>
      <td class="num">$${fmtNum(t.exit_price, 2)}</td>
      <td class="num">${t.hold_days}일</td>
      <td class="num ${clsSign(t.pnl_pct)}"><strong>${fmtPct(t.pnl_pct, 1)}</strong></td>
      <td>${t.exit_reason}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderIbkrPaper() {
  const kpiEl = document.getElementById("ibkr-kpis");
  const tbody = document.querySelector("#ibkr-holdings-table tbody");
  if (!kpiEl || !tbody) return;

  const { meta, assets, portfolios } = STATE.snapshot;
  const ledger = STATE.ibkrLedger || { cash_usd: 100000, holdings: {}, history: [], mode: "DRY_RUN", slippage_summary: {} };
  const holdings = ledger.holdings || {};
  const cashUsd = Number(ledger.cash_usd || 0);
  const targetAlloc = portfolios?.master_us_uk?.latest_allocation_pct || {};
  const slip = ledger.slippage_summary || {};

  let stockVal = 0;
  meta.asset_order.forEach((key) => {
    stockVal += Number(holdings[key] || 0) * Number(assets?.[key]?.live_signal?.close || 0);
  });
  const totalEq = Math.max(1e-9, cashUsd + stockVal);

  kpiEl.innerHTML = `
    <div class="stat-card"><div class="stat-lbl">시뮬레이터 상태</div><div class="stat-val">${ledger.mode === "DRY_RUN" ? "가상 모의투자" : ledger.mode}</div></div>
    <div class="stat-card"><div class="stat-lbl">US+UK 총 평가자산</div><div class="stat-val mono pos">$${fmtNum(totalEq, 2)}</div></div>
    <div class="stat-card"><div class="stat-lbl">가상 USD 현금</div><div class="stat-val mono">$${fmtNum(cashUsd, 2)}</div></div>
    <div class="stat-card"><div class="stat-lbl">평균 체결 슬리피지</div><div class="stat-val mono">${Number(slip.avg_slippage_bps || 0).toFixed(1)} bp</div></div>
    <div class="stat-card"><div class="stat-lbl">US / UK 평균(bp)</div><div class="stat-val mono">${Number(slip.us_avg_bps || 0).toFixed(0)} / ${Number(slip.uk_avg_bps || 0).toFixed(0)}</div></div>
    <div class="stat-card"><div class="stat-lbl">누적 체결 건수</div><div class="stat-val mono">${slip.total_fills || 0}건</div></div>
  `;

  tbody.innerHTML = "";
  meta.asset_order.forEach((key) => {
    const a = assets[key];
    if (!a) return;
    const px = Number(a.live_signal.close || 0);
    const qty = Number(holdings[key] || 0);
    const val = qty * px;
    const curW = (val / totalEq) * 100.0;
    const tgtW = Number(targetAlloc[key] ?? 0);
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono" style="color:${a.spec.color}"><strong>${a.spec.ticker}</strong></td>
      <td class="mono">${a.spec.market} · ${a.spec.exchange}</td>
      <td class="num">$${fmtNum(px, 2)}</td>
      <td class="num"><strong>${qty.toLocaleString("en-US")}</strong></td>
      <td class="num">$${fmtNum(val, 2)}</td>
      <td class="num">${curW.toFixed(1)}%</td>
      <td class="num pos"><strong>${tgtW.toFixed(1)}%</strong></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderKisPaper() {
  renderIbkrPaper();
  const { assets, portfolios } = STATE.snapshot;
  const ledger = STATE.kisLedger || { cash_usd: 100000, holdings: {}, history: [], mode: "DRY_RUN", last_updated: "" };
  const holdings = ledger.holdings || {};
  const cashUsd = Number(ledger.cash_usd || 0);
  const targetAlloc = portfolios?.us_core?.latest_allocation_pct || {};

  const usSpecs = [
    { key: "TQQQ", excd: "NASD" },
    { key: "SOXL", excd: "AMEX" },
  ];

  let stockVal = 0;
  usSpecs.forEach(({ key }) => {
    const qty = Number(holdings[key] || 0);
    const px = Number(assets?.[key]?.live_signal?.close || 0);
    stockVal += qty * px;
  });
  const totalEq = Math.max(1e-9, cashUsd + stockVal);

  document.getElementById("kis-kpis").innerHTML = `
    <div class="stat-card"><div class="stat-lbl">실행 모드</div><div class="stat-val">${ledger.mode || "DRY_RUN"}</div></div>
    <div class="stat-card"><div class="stat-lbl">총 평가자산</div><div class="stat-val mono pos">$${fmtNum(totalEq, 2)}</div></div>
    <div class="stat-card"><div class="stat-lbl">USD 예수금</div><div class="stat-val mono">$${fmtNum(cashUsd, 2)}</div></div>
    <div class="stat-card"><div class="stat-lbl">TQQQ 보유수량</div><div class="stat-val mono">${Number(holdings.TQQQ || 0).toLocaleString("en-US")} 주</div></div>
    <div class="stat-card"><div class="stat-lbl">SOXL 보유수량</div><div class="stat-val mono">${Number(holdings.SOXL || 0).toLocaleString("en-US")} 주</div></div>
    <div class="stat-card"><div class="stat-lbl">최근 원장 갱신</div><div class="stat-val mono" style="font-size:0.9rem">${ledger.last_updated ? ledger.last_updated.slice(0, 16).replace("T", " ") : "—"}</div></div>
  `;

  const hBody = document.querySelector("#kis-holdings-table tbody");
  hBody.innerHTML = "";
  usSpecs.forEach(({ key, excd }) => {
    const a = assets[key];
    if (!a) return;
    const px = Number(a.live_signal.close || 0);
    const qty = Number(holdings[key] || 0);
    const val = qty * px;
    const curW = (val / totalEq) * 100.0;
    const tgtW = Number(targetAlloc[key] ?? a.live_signal.target_weight_pct ?? 0);
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono" style="color:${a.spec.color}"><strong>${a.spec.ticker}</strong></td>
      <td class="mono">${excd}</td>
      <td class="num">$${fmtNum(px, 2)}</td>
      <td class="num"><strong>${qty.toLocaleString("en-US")}</strong></td>
      <td class="num">$${fmtNum(val, 2)}</td>
      <td class="num">${curW.toFixed(1)}%</td>
      <td class="num pos"><strong>${tgtW.toFixed(1)}%</strong></td>
    `;
    hBody.appendChild(tr);
  });

  const kBody = document.querySelector("#kis-ledger-table tbody");
  kBody.innerHTML = "";
  const hist = (ledger.history || []).slice().reverse();
  if (!hist.length) {
    kBody.innerHTML = `<tr><td colspan="9" class="muted" style="text-align:center;padding:18px;">아직 실행된 모의주문 기록이 없습니다.</td></tr>`;
    return;
  }
  hist.forEach((o) => {
    const isBuy = o.side === "BUY";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${o.market_date || "—"}</td>
      <td class="mono"><strong>${o.ticker}</strong></td>
      <td class="mono">${o.excd}</td>
      <td><span class="badge-pill ${isBuy ? "sev-buy" : "sev-sell"}">${o.side}</span></td>
      <td class="num">${Number(o.executed_qty ?? o.qty).toLocaleString("en-US")}</td>
      <td class="num">$${fmtNum(o.limit_price, 2)}</td>
      <td class="num">$${fmtNum(o.est_value_usd, 2)}</td>
      <td class="mono">${o.status}</td>
      <td>${o.reason || ""}</td>
    `;
    kBody.appendChild(tr);
  });
}

function renderOpsReport() {
  const ops = STATE.snapshot.ops_report;
  const badge = document.getElementById("ops-top-badge");
  const intWrap = document.getElementById("ops-integrations-strip");
  const tbody = document.querySelector("#ops-trigger-table tbody");
  if (!ops || !tbody) return;

  const top = ops.top_trusted_trigger;
  if (badge && top) {
    badge.textContent = `🏆 전 종목 최고 시그널: ${top.tag} (승률 ${top.win_rate_pct.toFixed(0)}% · 손익비 ${top.payoff_ratio.toFixed(2)})`;
  }
  const integ = ops.integrations || {};
  if (intWrap) {
    intWrap.innerHTML = `
      <div class="kpi-box">
        <span class="k-lbl">총 종료 거래 감사</span>
        <span class="k-val">${ops.total_closed_trades || 0}건</span>
        <span class="k-sub">5종목 16년 전체 결정론적 집계</span>
      </div>
      <div class="kpi-box">
        <span class="k-lbl">Stance 무백필 리더보드</span>
        <span class="k-val pos">${integ.stance_protocol || "stance/1"}</span>
        <span class="k-sub">대상 ${(integ.stance_symbols || []).join("·")} · Secret <code>STANCE_API_KEY</code></span>
      </div>
      <div class="kpi-box">
        <span class="k-lbl">텔레그램 데일리 브리핑</span>
        <span class="k-val pos">${integ.telegram_brief_ready ? "READY" : "OFF"}</span>
        <span class="k-sub">Secret <code>TELEGRAM_BOT_TOKEN</code>·<code>CHAT_ID</code></span>
      </div>
      <div class="kpi-box">
        <span class="k-lbl">주의 관찰(WATCH) 시그널</span>
        <span class="k-val ${(ops.watch_triggers || []).length ? "neg" : "pos"}">${(ops.watch_triggers || []).length}개</span>
        <span class="k-sub">기대값 < 0% 시 자동 경고 표시</span>
      </div>
    `;
  }

  tbody.innerHTML = "";
  const tierMap = {
    HIGH_TRUST: ["⭐ HIGH TRUST", "v-promoted"],
    WATCH: ["⚠️ WATCH", "v-rejected"],
    NEUTRAL: ["NEUTRAL", "v-kept"],
  };
  (ops.entry_triggers || []).forEach((r) => {
    const [tLbl, tCls] = tierMap[r.trust_tier] || tierMap.NEUTRAL;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono"><strong>${r.tag}</strong></td>
      <td class="num">${r.count}</td>
      <td class="num ${r.win_rate_pct >= 50 ? "pos" : "neg"}">${r.win_rate_pct.toFixed(1)}%</td>
      <td class="num pos">${fmtPct(r.avg_win_pct, 1)}</td>
      <td class="num neg">${fmtPct(r.avg_loss_pct, 1)}</td>
      <td class="num"><strong>${r.payoff_ratio.toFixed(2)}</strong></td>
      <td class="num ${clsSign(r.expectancy_pct)}"><strong>${fmtPct(r.expectancy_pct, 1)}</strong></td>
      <td class="num">${r.avg_hold_days.toFixed(0)}일</td>
      <td><span class="badge-pill ${tCls}">${tLbl}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderForwardLive() {
  const fl = STATE.snapshot.forward_live;
  const badge = document.getElementById("flive-stage-badge");
  const kpiWrap = document.getElementById("flive-kpi-strip");
  const tbody = document.querySelector("#flive-asset-table tbody");
  if (!fl || !kpiWrap || !tbody) return;

  // Older snapshots counted declarations before a T+1 close was available.
  const graded = fl.graded_forward_days || 0;
  const goal = fl.official_goal_days || 63;
  const progress = Math.min(100, 100 * graded / goal);
  if (badge) {
    const stage = graded >= goal ? "검증 완료" : fl.recorded_days ? "채점 중" : "기록 대기";
    badge.className = `badge-pill ${graded >= goal ? "v-promoted" : "v-kept"}`;
    badge.textContent = `${stage} · ${graded} / ${goal} 거래일 (${progress.toFixed(1)}%)`;
  }
  const st = fl.stance_sync || {};
  kpiWrap.innerHTML = `
    <div class="kpi-box">
      <span class="k-lbl">T+1 채점이 끝난 거래일</span>
      <span class="k-val">${graded} / ${goal}일</span>
      <span class="k-sub">최초 봉인 ${fl.first_signal_date || "—"} · 기록 ${fl.recorded_days || 0}일</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">라이브 누적 수익률 vs B&amp;H</span>
      <span class="k-val ${clsSign(fl.portfolio_cum_return_pct)}">${graded ? fmtPct(fl.portfolio_cum_return_pct, 2) : "—"}</span>
      <span class="k-sub">${graded ? `B&amp;H ${fmtPct(fl.portfolio_bh_return_pct, 2)} · 알파 ${fmtPct(fl.portfolio_alpha_pct, 2)}p` : "채점 대기"}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">라이브 방향 적중률 / MDD</span>
      <span class="k-val">${graded ? fmtPct(fl.overall_hit_rate_pct, 1, false) : "—"}</span>
      <span class="k-sub">${graded ? `실전 MDD ${fmtPct(fl.portfolio_mdd_pct, 2, false)}` : "채점 대기"}</span>
    </div>
    <div class="kpi-box">
      <span class="k-lbl">Stance 외부 봉인 상태</span>
      <span class="k-val pos">${st.mode || "READY"}</span>
      <span class="k-sub">누적 선언 ${st.total_declarations || 0}건 · 최근 ${st.last_market_date || "—"}</span>
    </div>
  `;

  tbody.innerHTML = "";
  Object.entries(fl.per_asset || {}).forEach(([k, stAsset]) => {
    const tr = document.createElement("tr");
    const scored = stAsset.graded_days > 0;
    tr.innerHTML = `
      <td class="mono"><strong>${stAsset.ticker || k}</strong></td>
      <td class="num">${stAsset.signal_days}일</td>
      <td class="num">${stAsset.graded_days}일</td>
      <td class="num ${clsSign(stAsset.cum_return_pct)}"><strong>${scored ? fmtPct(stAsset.cum_return_pct, 2) : "—"}</strong></td>
      <td class="num ${clsSign(stAsset.bh_return_pct)}">${scored ? fmtPct(stAsset.bh_return_pct, 2) : "—"}</td>
      <td class="num ${clsSign(stAsset.alpha_pct)}"><strong>${scored ? fmtPct(stAsset.alpha_pct, 2) + "p" : "—"}</strong></td>
      <td class="num">${scored ? fmtPct(stAsset.hit_rate_pct, 1, false) : "—"}</td>
      <td class="num">${Number(stAsset.avg_weight_pct || 0).toFixed(0)}%</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderAudit() {
  renderForwardLive();
  renderOpsReport();
  const { meta, assets, signal_ledger_tail } = STATE.snapshot;
  const cBody = document.querySelector("#calib-table tbody");
  cBody.innerHTML = "";
  meta.asset_order.forEach((k) => {
    const a = assets[k];
    const spec = a.spec;
    const cal = a.synthetic_calibration;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono" style="color:${spec.color}"><strong>${spec.ticker}</strong></td>
      <td class="mono">${spec.underlying}</td>
      <td class="num">${spec.leverage.toFixed(0)}x</td>
      <td class="mono">${cal.actual_start}</td>
      <td class="num">${cal.overlap_days}일</td>
      <td class="num pos">${cal.daily_corr.toFixed(3)}</td>
      <td class="num">${spec.one_way_cost_bps.toFixed(0)} bp</td>
    `;
    cBody.appendChild(tr);
  });

  const lBody = document.querySelector("#ledger-table tbody");
  lBody.innerHTML = "";
  (signal_ledger_tail || []).forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${r.date}</td>
      <td class="mono"><strong>${r.ticker}</strong></td>
      <td><span class="badge-pill sev-${r.action_severity || "cash"}">${r.action_badge || r.action_tag}</span></td>
      <td class="num">$${fmtNum(r.close, 2)}</td>
      <td class="num"><strong>${Number(r.target_weight_pct).toFixed(0)}%</strong></td>
      <td class="mono muted">${r.regime}</td>
      <td class="num">${Number(r.ai_win_prob_pct).toFixed(1)}%</td>
      <td>${r.reason}</td>
    `;
    lBody.appendChild(tr);
  });
}

function baseChartOptions({ yScale = "linear", yPrefix = "", ySuffix = "" } = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11 } } },
    },
    scales: {
      x: { ticks: { color: "#64748b", maxTicksLimit: 9 }, grid: { color: "rgba(148,163,184,0.06)" } },
      y: {
        type: yScale,
        ticks: {
          color: "#94a3b8",
          callback: (v) => {
            const n = Number(v);
            if (Math.abs(n) >= 1000) return `${yPrefix}${(n / 1000).toFixed(1)}k${ySuffix}`;
            return `${yPrefix}${n.toFixed(Math.abs(n) < 5 ? 2 : 0)}${ySuffix}`;
          },
        },
        grid: { color: "rgba(148,163,184,0.08)" },
      },
    },
  };
}

document.addEventListener("DOMContentLoaded", init);

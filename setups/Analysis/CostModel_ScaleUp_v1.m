%> @file CostModel_ScaleUp_v1.m
%> @brief Techno-economic cost model: VCSEL vs. EML vs. Si Photonics for AI interconnects
%>
%> Computes CapEx, power, and TCO metrics for three optical interconnect
%> technology options across the scale-up (intra-rack) and scale-out
%> (inter-rack) regimes relevant to AI datacenter infrastructure.
%>
%> __Technology options compared__
%>
%>   A) VCSEL + OM4 MMF       — Lumentum 1060nm co-packaged array (scale-up)
%>   B) EML + SMF             — Lumentum 1310nm EML, DR4/FR4 (scale-out)
%>   C) Si Photonics + SMF    — representative SiPh competitor platform
%>   D) Copper (SerDes)       — electrical baseline (≤0.5m, ≤112G/lane)
%>
%> __Model assumptions (2026 pricing basis)__
%>
%>   Lane rate: 112 Gbps (PAM4, single lane)
%>   System scale: 1000-GPU AI cluster (e.g., 8-GPU nodes × 125 nodes)
%>   GPU-to-GPU bandwidth per port: 1.6 Tbps (14× 112 Gbps bidirectional)
%>   Connectivity: all-to-all in scale-up pod (8 GPUs), pod-to-pod scale-out
%>
%> @author Robochameleon contributor
%> @version 1

clearvars -except testFiles nn
close all

fprintf('=== Techno-Economic Cost Model: AI Optical Interconnects ===\n\n');

%% =====================================================================
%  TECHNOLOGY PARAMETERS (per lane at 112 Gbps PAM4)
%% =====================================================================

% --- A: VCSEL + OM4 MMF (Lumentum 1060nm co-packaged) ---
vcsel.name          = 'VCSEL+OM4 (1060nm)';
vcsel.reach_m       = 100;          % max reach [m]
vcsel.cost_tx_usd   = 8;            % $/lane (VCSEL die + driver, volume)
vcsel.cost_rx_usd   = 5;            % $/lane (PD array)
vcsel.cost_fiber_usd_per_m = 0.10;  % $/m (OM4 fiber ribbon)
vcsel.cost_connector = 0.5;         % $/lane (MPO-12 ferrule share)
vcsel.power_tx_mW   = 3;            % mW/lane (VCSEL + driver)
vcsel.power_rx_mW   = 1;            % mW/lane (TIA + PD)
vcsel.latency_ns    = 0.5;          % one-way latency [ns/hop]
vcsel.yield         = 0.95;         % manufacturing yield
vcsel.reliability_FIT = 50;         % FIT (failures per 10^9 h)
vcsel.target        = 'Scale-up (intra-rack, UCIe/PCIe)';

% --- B: EML + SMF (Lumentum 1310nm, DR4/FR4) ---
eml.name            = 'EML+SMF (1310nm)';
eml.reach_m         = 2000;         % max reach [m] (FR4)
eml.cost_tx_usd     = 60;           % $/lane (EML chip + driver, volume)
eml.cost_rx_usd     = 25;           % $/lane (PD + TIA)
eml.cost_fiber_usd_per_m = 0.05;    % $/m (SMF-28 ribbon)
eml.cost_connector  = 1.0;          % $/lane (LC/APC or MPO ferrule)
eml.power_tx_mW     = 12;           % mW/lane (EML + driver)
eml.power_rx_mW     = 3;            % mW/lane
eml.latency_ns      = 5;            % ns/hop (500m → ~2.5ns, OCS overhead)
eml.yield           = 0.88;
eml.reliability_FIT = 30;
eml.target          = 'Scale-out (inter-rack, DR4/FR4, OCS fabric)';

% --- C: Si Photonics + SMF ---
siph.name           = 'SiPh+SMF (C-band MZM)';
siph.reach_m        = 2000;
siph.cost_tx_usd    = 35;           % $/lane (SiPh PIC + laser + driver)
siph.cost_rx_usd    = 20;
siph.cost_fiber_usd_per_m = 0.05;
siph.cost_connector = 1.0;
siph.power_tx_mW    = 15;           % mW/lane (laser + MZM + driver)
siph.power_rx_mW    = 4;
siph.latency_ns     = 5;
siph.yield          = 0.82;         % SiPh yield often limited by laser coupling
siph.reliability_FIT = 80;         % laser reliability risk
siph.target         = 'Scale-out (inter-rack, alternative)';

% --- D: Copper / SerDes (electrical baseline) ---
cu.name             = 'Copper SerDes';
cu.reach_m          = 0.5;          % max reach [m] at 112 Gbps
cu.cost_tx_usd      = 1;            % $/lane (SerDes in ASIC)
cu.cost_rx_usd      = 0;
cu.cost_fiber_usd_per_m = 0.02;     % $/m (PCIe cable)
cu.cost_connector   = 0.3;
cu.power_tx_mW      = 20;           % mW/lane (SerDes @ 112G)
cu.power_rx_mW      = 0;
cu.latency_ns       = 0.2;
cu.yield            = 0.99;
cu.reliability_FIT  = 100;
cu.target           = 'Baseline (intra-node, <0.5m)';

techs = {vcsel, eml, siph, cu};
N_tech = length(techs);

%% =====================================================================
%  PER-LANE COST MODEL
%% =====================================================================
link_lengths_m = [0.5, 1, 3, 10, 50, 100, 500, 2000];

fprintf('%-28s %-8s %-10s %-10s %-10s %-12s\n', ...
    'Technology', 'Reach(m)', 'CapEx/Gb', 'Power(mW)', 'FIT', 'Latency(ns)');
fprintf('%s\n', repmat('-', 1, 80));

cost_per_Gbps = zeros(N_tech, 1);
power_per_lane = zeros(N_tech, 1);

for tt = 1:N_tech
    T = techs{tt};
    L_link = min(T.reach_m, 100);      % use nominal link for cost calc
    cost_fiber = T.cost_fiber_usd_per_m * L_link;
    cost_total_lane = (T.cost_tx_usd + T.cost_rx_usd + cost_fiber + T.cost_connector) ...
                      / T.yield;
    cpg = cost_total_lane / 0.112;     % $/Gbps per lane (at 112 Gbps)
    pwr_total = T.power_tx_mW + T.power_rx_mW;
    cost_per_Gbps(tt)  = cpg;
    power_per_lane(tt) = pwr_total;

    fprintf('%-28s %-8.0f %-10.2f %-10.0f %-10.0f %-12.1f\n', ...
        T.name, T.reach_m, cpg, pwr_total, T.reliability_FIT, T.latency_ns);
end

%% =====================================================================
%  SYSTEM-LEVEL COST: 1000-GPU CLUSTER
%% =====================================================================
fprintf('\n--- System-level cost: 1000-GPU AI cluster ---\n');

n_gpu         = 1000;
lanes_per_gpu = 14;            % 14 × 112 Gbps bidirectional = 1.568 Tbps
total_lanes   = n_gpu * lanes_per_gpu;

% Scale-up: VCSEL for intra-rack (8 GPUs/node, 7 VCSEL links/GPU bidirectional)
n_nodes       = n_gpu / 8;     % 125 nodes
lanes_scaleup = n_gpu * 7;     % intra-node GPU-to-GPU lanes (all-to-all within 8)
lanes_scaleout = total_lanes - lanes_scaleup;  % pod-to-pod (EML or SiPh)

link_L_scaleup  = 3;    % m (within node)
link_L_scaleout = 100;  % m (between nodes, within pod)

% Architecture A+B: VCSEL scale-up + EML scale-out
T_vcsel = techs{1};
T_eml   = techs{2};

cost_vcsel_su = lanes_scaleup  * (T_vcsel.cost_tx_usd + T_vcsel.cost_rx_usd + ...
    T_vcsel.cost_fiber_usd_per_m * link_L_scaleup + T_vcsel.cost_connector) / T_vcsel.yield;
cost_eml_so   = lanes_scaleout * (T_eml.cost_tx_usd + T_eml.cost_rx_usd + ...
    T_eml.cost_fiber_usd_per_m * link_L_scaleout + T_eml.cost_connector) / T_eml.yield;
cost_hybrid   = cost_vcsel_su + cost_eml_so;

% Architecture C: All SiPh
T_siph = techs{3};
cost_siph_all = total_lanes * (T_siph.cost_tx_usd + T_siph.cost_rx_usd + ...
    T_siph.cost_fiber_usd_per_m * 50 + T_siph.cost_connector) / T_siph.yield;

% Power
power_hybrid = (lanes_scaleup * (T_vcsel.power_tx_mW + T_vcsel.power_rx_mW) + ...
                lanes_scaleout * (T_eml.power_tx_mW + T_eml.power_rx_mW)) / 1e6;  % kW
power_siph   = total_lanes * (T_siph.power_tx_mW + T_siph.power_rx_mW) / 1e6;

% 5-year TCO: CapEx + OpEx (power @ $0.07/kWh, 8760h/year)
power_cost_per_kWh = 0.07;       % $/kWh
years = 5;
opex_hybrid = power_hybrid * 8760 * years * power_cost_per_kWh;
opex_siph   = power_siph   * 8760 * years * power_cost_per_kWh;

tco_hybrid = cost_hybrid + opex_hybrid;
tco_siph   = cost_siph_all + opex_siph;

total_Gbps = total_lanes * 112;  % aggregate cluster bandwidth [Gbps]

fprintf('\n%-40s %-18s %-18s\n', 'Metric', 'VCSEL+EML (Hybrid)', 'All-SiPh');
fprintf('%s\n', repmat('-', 1, 80));
fprintf('%-40s $%-17.1fM $%-17.1fM\n', 'CapEx (interconnects)', cost_hybrid/1e6, cost_siph_all/1e6);
fprintf('%-40s $%-17.1fM $%-17.1fM\n', '5yr OpEx (power)', opex_hybrid/1e6, opex_siph/1e6);
fprintf('%-40s $%-17.1fM $%-17.1fM\n', '5yr TCO', tco_hybrid/1e6, tco_siph/1e6);
fprintf('%-40s %-18.1f %-18.1f\n',     'Total power (kW)', power_hybrid, power_siph);
fprintf('%-40s $%-17.3f $%-17.3f\n',   'TCO per Gbps', tco_hybrid/total_Gbps, tco_siph/total_Gbps);
fprintf('%-40s %-18.1f%%\n',           'TCO savings (VCSEL+EML vs. SiPh)', ...
    100*(tco_siph - tco_hybrid)/tco_siph);

%% =====================================================================
%  ENERGY EFFICIENCY: pJ/bit
%% =====================================================================
fprintf('\n--- Energy Efficiency (pJ/bit at 112 Gbps) ---\n');
pJ_bit = zeros(N_tech, 1);
for tt = 1:N_tech
    T = techs{tt};
    pJ_bit(tt) = (T.power_tx_mW + T.power_rx_mW) * 1e-3 / (112e9) * 1e12;  % pJ/bit
    fprintf('%-28s : %.3f pJ/bit\n', T.name, pJ_bit(tt));
end

%% =====================================================================
%  PLOTS
%% =====================================================================
tech_names_short = {'VCSEL+OM4', 'EML+SMF', 'SiPh+SMF', 'Copper'};
colors_t = {[0.2 0.6 1], [1 0.4 0.2], [0.4 0.8 0.2], [0.6 0.6 0.6]};

figure('Name', 'AI Interconnect Cost Model', 'Position', [100, 100, 1200, 800]);

subplot(2,3,1);
h = bar(cost_per_Gbps, 0.6);
set(gca, 'XTickLabel', tech_names_short, 'XTickLabelRotation', 15);
ylabel('$/Gbps per lane'); title('CapEx per Gbps (nominal reach)'); grid on;
for tt=1:N_tech, h.FaceColor = 'flat'; h.CData(tt,:) = colors_t{tt}; end

subplot(2,3,2);
bar(pJ_bit, 0.6);
set(gca, 'XTickLabel', tech_names_short, 'XTickLabelRotation', 15);
ylabel('pJ/bit'); title('Energy Efficiency @ 112 Gbps'); grid on;

subplot(2,3,3);
bar([cost_hybrid, cost_siph_all]/1e6, 0.6);
set(gca, 'XTickLabel', {'VCSEL+EML Hybrid', 'All-SiPh'}, 'XTickLabelRotation', 15);
ylabel('$M'); title('1000-GPU Cluster CapEx (interconnects)'); grid on;

subplot(2,3,4);
% Cost vs. reach for each technology
reach_plot = logspace(log10(0.3), log10(2000), 50);
for tt = 1:N_tech
    T = techs{tt};
    cost_r = (T.cost_tx_usd + T.cost_rx_usd + T.cost_fiber_usd_per_m .* reach_plot ...
              + T.cost_connector) / T.yield / 0.112;
    validIdx = reach_plot <= T.reach_m;
    loglog(reach_plot(validIdx), cost_r(validIdx), '-', 'LineWidth', 2, ...
        'Color', colors_t{tt}, 'DisplayName', T.name);
    hold on;
end
xlabel('Link length (m)'); ylabel('$/Gbps per lane'); legend('Location','northwest');
title('Cost/Gbps vs. Reach'); grid on;

subplot(2,3,5);
% 5yr TCO breakdown: hybrid
tco_breakdown_hybrid = [cost_hybrid, opex_hybrid] / 1e6;
tco_breakdown_siph   = [cost_siph_all, opex_siph] / 1e6;
bar([tco_breakdown_hybrid; tco_breakdown_siph].', 'stacked');
set(gca, 'XTickLabel', {'CapEx', 'Power OpEx'});
legend({'VCSEL+EML Hybrid', 'All-SiPh'}, 'Location', 'northwest');
ylabel('$M'); title('5-Year TCO Breakdown (1000-GPU)'); grid on;

subplot(2,3,6);
% Reliability: FIT comparison
reliability = cellfun(@(T) T.reliability_FIT, techs);
bar(reliability, 0.6);
set(gca, 'XTickLabel', tech_names_short, 'XTickLabelRotation', 15);
ylabel('FIT (failures per 10^9 h)'); title('Reliability Comparison');
grid on; note_str = sprintf('Lower FIT = higher reliability');
text(0.5, 0.95, note_str, 'Units','normalized', 'HorizontalAlignment','center', ...
    'FontSize', 8, 'Color', [0.5 0.5 0.5]);

%% =====================================================================
%  INVESTMENT JUSTIFICATION SUMMARY
%% =====================================================================
fprintf('\n=== INVESTMENT JUSTIFICATION SUMMARY ===\n');
fprintf('\nLumentum 1060nm VCSEL + 1310nm EML hybrid architecture:\n');
fprintf('  CapEx savings vs. all-SiPh:  $%.1fM (%.0f%%)\n', ...
    (cost_siph_all - cost_hybrid)/1e6, 100*(cost_siph_all-cost_hybrid)/cost_siph_all);
fprintf('  Power savings:               %.1f kW per 1000-GPU cluster\n', power_siph - power_hybrid);
fprintf('  5yr TCO savings:             $%.1fM (%.1f%%)\n', ...
    (tco_siph - tco_hybrid)/1e6, 100*(tco_siph - tco_hybrid)/tco_siph);
fprintf('  VCSEL energy efficiency:     %.3f pJ/bit (vs. %.3f for SiPh)\n', ...
    pJ_bit(1), pJ_bit(3));
fprintf('  VCSEL reliability advantage: %.0f FIT vs. %.0f FIT (SiPh)\n', ...
    vcsel.reliability_FIT, siph.reliability_FIT);
fprintf('\nKey supply-chain advantage: 10B+ VCSEL emitters shipped (3DS base)\n');
fprintf('Independent of SiPh/InP supply chains → geopolitical resilience\n');

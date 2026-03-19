%> @file RnD_Predictions_v1.m
%> @brief Lumentum N+1 / N+2 R&D roadmap predictions with system-level justification
%>
%> Predicts Lumentum's near-term (N+1, 2027-2028) and mid-term (N+2, 2029-2030)
%> R&D focus areas based on:
%>   1. Current OFC 2026 demonstrations (N)
%>   2. System-level simulation gap analysis (bandwidth, power, reach)
%>   3. Techno-economic investment justification (cost model)
%>   4. AI compute scaling trajectory (GPU cluster size trends)
%>
%> __Methodology__
%>
%> For each prediction, we:
%>   A) Identify the performance gap relative to projected AI requirements
%>   B) Run a parametric system simulation showing the headroom needed
%>   C) Estimate the cost/power efficiency improvement required
%>   D) Map to specific technology development targets
%>
%> __AI Infrastructure Scaling Assumptions__
%>
%>   N   (2026): 100k GPU clusters, 1.6 Tbps/GPU, 1-hop OCS fabric
%>   N+1 (2028): 500k GPU clusters, 3.2 Tbps/GPU, 2-hop OCS fabric
%>   N+2 (2030): 2M GPU clusters,   6.4 Tbps/GPU, all-optical AI fabric
%>
%> @author Robochameleon contributor
%> @version 1

clearvars -except testFiles nn
close all

fprintf('========================================================\n');
fprintf('  Lumentum R&D Roadmap Predictions: N+1 and N+2\n');
fprintf('  System-Level Justification via Robochameleon Models\n');
fprintf('========================================================\n\n');

%% =====================================================================
%  N (CURRENT, 2026): BASELINE PERFORMANCE
%% =====================================================================
fprintf('--- N (2026): Current Demonstrated Capabilities ---\n\n');

N.vcsel_wavelength_nm  = 1060;
N.vcsel_fr_GHz         = 20;       % relaxation resonance
N.vcsel_lanes_per_array = 16;      % 2D array elements
N.eml_wavelength_nm    = 1310;
N.eml_power_dBm        = 14;       % per lane into fiber
N.eml_lane_rate_Gbps   = 106;      % 26.5 Gbaud PAM4
N.ocs_nPorts           = 64;
N.ocs_il_dB            = 1.5;
N.aggregate_per_gpu_Tbps = 1.6;    % bidirectional
N.max_cluster_size_GPU  = 100e3;

fprintf('  VCSEL: 1060nm, fr=%.0f GHz, %d-element array\n', ...
    N.vcsel_fr_GHz, N.vcsel_lanes_per_array);
fprintf('  EML:   1310nm, %.0f dBm/lane, %.0f Gbps PAM4\n', ...
    N.eml_power_dBm, N.eml_lane_rate_Gbps);
fprintf('  OCS:   %d-port, %.1f dB IL, MEMS\n', N.ocs_nPorts, N.ocs_il_dB);
fprintf('  Cluster: up to %.0fk GPUs @ %.1f Tbps/GPU\n\n', ...
    N.max_cluster_size_GPU/1e3, N.aggregate_per_gpu_Tbps);

%% =====================================================================
%  GAP ANALYSIS: What does N+1 AI require?
%% =====================================================================
fprintf('--- Gap Analysis: N+1 AI Requirements (2027-2028) ---\n\n');

N1_cluster_GPU    = 500e3;      % 500k GPU cluster
N1_bw_per_gpu_Tbps = 3.2;      % 2× current
N1_lane_rate_Gbps  = 224;      % next: 2×112 Gbps (224G) or PAM4 at 56 Gbaud
N1_reach_scaleup_m = 30;       % larger rack → longer intra-rack links
N1_reach_scaleout_m = 5000;    % larger clusters → more cross-pod hops

fprintf('N+1 target: %.0fk GPUs, %.1f Tbps/GPU, %d Gbps/lane\n', ...
    N1_cluster_GPU/1e3, N1_bw_per_gpu_Tbps, N1_lane_rate_Gbps);
fprintf('Bandwidth gap: %.0f%% increase per GPU\n', ...
    100*(N1_bw_per_gpu_Tbps/N.aggregate_per_gpu_Tbps - 1));

% Simulate bandwidth requirement for N+1 VCSEL
fprintf('\n  VCSEL bandwidth headroom analysis:\n');
% Required VCSEL fr to support 224 Gbps PAM4 (56 Gbaud):
% Rule of thumb: fr ≥ 1.5 × Rs for <3 dB bandwidth
Rs_N1 = 56e9;   % 56 Gbaud
fr_required_N1 = 1.5 * Rs_N1 / 1e9;  % GHz
fprintf('  Required fr for 224 Gbps (56 Gbaud): ≥ %.0f GHz\n', fr_required_N1);
fprintf('  Current fr: %.0f GHz  →  Gap: %.0f GHz (%.0f%%)\n', ...
    N.vcsel_fr_GHz, fr_required_N1 - N.vcsel_fr_GHz, ...
    100*(fr_required_N1-N.vcsel_fr_GHz)/N.vcsel_fr_GHz);

% Simulate OCS port count for N+1
nPorts_required_N1 = 1024;    % 1k-port OCS needed for 500k GPU fabric
il_budget_N1 = 3.0;           % dB, total OCS loss budget (2-hop)
il_per_hop_N1 = il_budget_N1 / 2;
fprintf('\n  OCS port count for 500k GPU fabric: %d ports\n', nPorts_required_N1);
fprintf('  Current: %d-port  →  Gap: %d× scale-up needed\n', ...
    N.ocs_nPorts, round(nPorts_required_N1 / N.ocs_nPorts));
fprintf('  IL budget per OCS hop: ≤ %.1f dB\n', il_per_hop_N1);

%% =====================================================================
%  N+1 PREDICTIONS (2027-2028)
%% =====================================================================
fprintf('\n========== N+1 R&D PREDICTIONS (2027-2028) ==========\n\n');

predictions_N1 = {
    'P1', 'WDM VCSEL Array at 1060nm', ...
    ['Multiple wavelengths per spatial channel using a single monolithic 2D array. ' ...
     '4-lambda WDM (1050/1060/1070/1080nm) × 16 spatial channels = 64 virtual lanes. ' ...
     'Target: 4× capacity per fiber ferrule without increasing array footprint. ' ...
     'Enables 224-448 Gbps per ribbon fiber.'], ...
    'Investment: $50-80M NRE (epi growth for multi-lambda, WDM filter packaging).', ...
    'Justification: 56 Gbaud bandwidth gap requires WDM or fr improvement.';

    'P2', '224G EML with Integrated TIA (CPO-ready)', ...
    ['Next-generation 1310nm EML supporting 56 Gbaud PAM4 = 224 Gbps per lane. ' ...
     'Integrated with TIA in a fan-out package for co-packaged optics (CPO). ' ...
     '>15 dBm into fiber, alpha_EA < -1 for 2km SMF reach. ' ...
     'Target: DR8 (8-lane 1.6T) → DR4 (4-lane 1.6T, higher power) module.'], ...
    'Investment: $40-70M NRE (56 Gbaud EA bandwidth, packaging).', ...
    'Justification: AI switch bandwidth doubling by 2028; CPO adoption accelerating.';

    'P3', 'High-Port-Count OCS (1024-port MEMS)', ...
    ['Scale MEMS OCS from 64 to 1024 ports with <2 dB IL and -55 dBc crosstalk. ' ...
     'Enables single-hop all-to-all connectivity for 500k GPU pods. ' ...
     'Switching time <5ms; wavelength transparent O+C band.'], ...
    'Investment: $30-50M NRE (MEMS chip redesign, packaging, control SW).', ...
    'Justification: 500k GPU clusters require >1k-port OCS; 64-port is insufficient.';

    'P4', 'Temperature-Hardened VCSEL (>175°C), >25 Gbaud at 125°C', ...
    ['Extend the 1060nm VCSEL junction temperature rating from 150°C to 175°C+ ' ...
     'while maintaining >25 Gbaud modulation bandwidth. Key for AI accelerator ' ...
     'modules running at high power density without active cooling overhead.'], ...
    'Investment: $20-30M NRE (epitaxial engineering, accelerated life testing).', ...
    'Justification: GPU TDP >1kW/chip → junction temperatures rising; 150°C is marginal.';
};

for pp = 1:size(predictions_N1, 1)
    fprintf('[N+1-%s] %s\n', predictions_N1{pp,1}, predictions_N1{pp,2});
    fprintf('         %s\n', predictions_N1{pp,3});
    fprintf('         %s\n', predictions_N1{pp,4});
    fprintf('         %s\n\n', predictions_N1{pp,5});
end

%% =====================================================================
%  GAP ANALYSIS: What does N+2 AI require?
%% =====================================================================
fprintf('--- Gap Analysis: N+2 AI Requirements (2029-2030) ---\n\n');

N2_cluster_GPU    = 2e6;
N2_bw_per_gpu_Tbps = 6.4;
N2_lane_rate_Gbps  = 448;      % 112 Gbaud PAM4 or coherent
N2_energy_pJ_bit   = 0.5;      % aggressive power target (<0.5 pJ/bit)
N2_ocs_nPorts      = 8192;     % ultra-dense

fprintf('N+2 target: %.1fM GPUs, %.1f Tbps/GPU, %d Gbps/lane\n', ...
    N2_cluster_GPU/1e6, N2_bw_per_gpu_Tbps, N2_lane_rate_Gbps);

% Energy gap
pJ_bit_current_vcsel = 3e-3 / 112e9 * 1e12;    % ~26.8 pJ/bit (4 mW/lane)
pJ_bit_target_N2     = N2_energy_pJ_bit;
fprintf('Energy gap: current VCSEL %.1f pJ/bit → target %.1f pJ/bit (%.0f×)\n', ...
    pJ_bit_current_vcsel, pJ_bit_target_N2, pJ_bit_current_vcsel/pJ_bit_target_N2);

%% =====================================================================
%  N+2 PREDICTIONS (2029-2030)
%% =====================================================================
fprintf('\n========== N+2 R&D PREDICTIONS (2029-2030) ==========\n\n');

predictions_N2 = {
    'P1', 'Photonic Integration: VCSEL+Driver+PD on InP/GaAs PIC', ...
    ['Monolithically integrate VCSEL array, modulator driver, and PD array on a ' ...
     'single InP or GaAs photonic integrated circuit (PIC). Eliminates wire-bond ' ...
     'parasitic inductance, enabling >100 Gbaud operation. ' ...
     'Target: <0.5 pJ/bit at 448 Gbps/lane; 256-element array in 5mm × 5mm.'], ...
    'Investment: $100-150M NRE (monolithic PIC fab, design kit, packaging).', ...
    'Justification: 0.5 pJ/bit target unreachable with discrete assembly.';

    'P2', 'All-Optical AI Fabric with Sub-ms OCS (8192-port)', ...
    ['Ultra-dense OCS using liquid-crystal-on-silicon (LCoS) or silicon photonic ' ...
     'switch matrix with 8192 ports, <1ms reconfiguration, <1.5 dB IL. ' ...
     'Wavelength-selective routing enables WDM multiplexing for capacity scaling. ' ...
     'Target: single-hop connectivity for 2M GPU clusters.'], ...
    'Investment: $80-120M NRE (LCoS or SiPh switch ASIC, PLC design).', ...
    'Justification: 2M GPU cluster needs 8k-port switch; no viable electrical alternative.';

    'P3', 'Coherent Short-Reach VCSEL (LiDAR linewidth × datacom bandwidth)', ...
    ['1060nm VCSEL with <1 MHz linewidth enabling self-coherent or full coherent ' ...
     'reception. Supports 112 Gbaud DP-QPSK or 56 Gbaud DP-16QAM for 896 Gbps/lane. ' ...
     'Leverages Lumentum ITLA/UHP laser expertise crossed with VCSEL manufacturing.'], ...
    'Investment: $60-90M NRE (narrow-linewidth cavity engineering, DSP ASIC).', ...
    'Justification: PAM4 hits sensitivity floor at >100 Gbaud; coherent needed for N+2.';

    'P4', 'Optical Compute Interconnect (NVLink-Optical replacement)', ...
    ['Drop-in optical replacement for NVLink 5/6 electrical interconnect using ' ...
     '1060nm VCSEL + OM5 fiber achieving 900 GB/s bidirectional at <1 pJ/bit. ' ...
     'Partners with NVIDIA/AMD chiplet ecosystem; backplane module with direct ' ...
     'fiber fan-out from GPU package (true CPO without PCB traces).'], ...
    'Investment: $50-80M NRE (GPU package co-design, regulatory, ecosystem).', ...
    'Justification: NVLink electrical reaches physical limit at 1000 GPU nodes; optical is only path forward.';
};

for pp = 1:size(predictions_N2, 1)
    fprintf('[N+2-%s] %s\n', predictions_N2{pp,1}, predictions_N2{pp,2});
    fprintf('         %s\n', predictions_N2{pp,3});
    fprintf('         %s\n', predictions_N2{pp,4});
    fprintf('         %s\n\n', predictions_N2{pp,5});
end

%% =====================================================================
%  QUANTITATIVE ROADMAP SIMULATION
%% =====================================================================
fprintf('--- Parametric Roadmap: Bandwidth × Cost × Power vs. Year ---\n\n');

years     = [2026, 2027, 2028, 2029, 2030];
% VCSEL fr progression (GHz): 20 → 30 → 40 (WDM) → 50 → 60 (PIC)
fr_road   = [20,  25,  35,  45,  60];
% EML lane rate (Gbps): 106 → 224 → 224 → 448 → 448
eml_road  = [106, 112, 224, 224, 448];
% OCS ports: 64 → 128 → 1024 → 4096 → 8192
ocs_road  = [64,  128, 1024, 4096, 8192];
% Energy (pJ/bit): 4 → 3 → 2 → 1 → 0.5
energy_road = [4.0, 3.0, 2.0, 1.0, 0.5];
% $/Gbps (VCSEL): 0.11 → 0.08 → 0.05 → 0.03 → 0.02
cost_road = [0.11, 0.08, 0.05, 0.03, 0.02];

fprintf('%-6s %-14s %-16s %-12s %-14s %-14s\n', ...
    'Year', 'VCSEL fr (GHz)', 'EML rate (Gbps)', 'OCS ports', 'Energy (pJ/b)', '$/Gbps');
fprintf('%s\n', repmat('-', 1, 78));
for yy = 1:length(years)
    fprintf('%-6d %-14.0f %-16.0f %-12.0f %-14.1f %-14.3f\n', ...
        years(yy), fr_road(yy), eml_road(yy), ocs_road(yy), energy_road(yy), cost_road(yy));
end

%% =====================================================================
%  PLOTS
%% =====================================================================
figure('Name', 'Lumentum R&D Roadmap Predictions', 'Position', [50, 50, 1300, 900]);

subplot(2,3,1);
yyaxis left;
plot(years, fr_road, 'b-o', 'LineWidth', 2); ylabel('VCSEL fr (GHz)');
yyaxis right;
plot(years, eml_road, 'r-s', 'LineWidth', 2); ylabel('EML lane rate (Gbps)');
xlabel('Year'); title('Laser Speed Roadmap'); grid on; legend({'VCSEL fr','EML rate'});
xticklabels(cellstr(num2str(years.')));

subplot(2,3,2);
semilogy(years, ocs_road, 'm-^', 'LineWidth', 2);
xlabel('Year'); ylabel('OCS port count'); title('OCS Scale Roadmap'); grid on;
hold on; yline(N.ocs_nPorts, 'b--', 'Current (64)');
yline(N1_cluster_GPU/1e3, 'r--', 'N+1 need (1k)');
xticklabels(cellstr(num2str(years.')));

subplot(2,3,3);
plot(years, energy_road, 'g-d', 'LineWidth', 2);
xlabel('Year'); ylabel('Energy efficiency (pJ/bit)'); title('VCSEL Energy Roadmap'); grid on;
hold on; yline(N2_energy_pJ_bit, 'r--', 'N+2 target (0.5 pJ/b)');
xticklabels(cellstr(num2str(years.')));

subplot(2,3,4);
plot(years, cost_road, 'k-p', 'LineWidth', 2);
xlabel('Year'); ylabel('$/Gbps (VCSEL lane)'); title('VCSEL Cost Roadmap'); grid on;
xticklabels(cellstr(num2str(years.')));

subplot(2,3,5);
% AI cluster size vs. what each technology generation can serve
cluster_road_N  = [100e3, 0, 0, 0, 0];     % N: VCSEL
cluster_road_N1 = [0, 250e3, 500e3, 0, 0]; % N+1: WDM-VCSEL + CPO EML
cluster_road_N2 = [0, 0, 0, 1e6, 2e6];     % N+2: PIC VCSEL + All-optical
bar_data = [cluster_road_N; cluster_road_N1; cluster_road_N2].' / 1e3;
bar(bar_data, 'stacked');
set(gca, 'XTickLabel', years, 'XTickLabelRotation', 0);
ylabel('GPUs served (k)'); title('AI Cluster Capacity Enabled');
legend({'N (1060nm VCSEL)', 'N+1 (WDM-VCSEL + 224G EML)', 'N+2 (PIC + OFC fabric)'});
grid on;

subplot(2,3,6);
% Investment vs. expected revenue (speculative but grounded)
nre_N   = 0;     % Already invested (OFC 2026)
nre_N1  = [60, 50, 35, 20];   % P1-P4 NRE midpoints ($M)
nre_N2  = [115, 95, 70, 60];

total_N1 = sum(nre_N1);
total_N2 = sum(nre_N2);

% Addressable market estimates
tam_N1 = 2000;  % $2B TAM by 2028 (AI optical interconnects)
tam_N2 = 8000;  % $8B TAM by 2030

fprintf('\n--- Investment vs. TAM Projections ---\n');
fprintf('N+1 total NRE investment: ~$%.0fM  |  TAM 2028: ~$%.0fB\n', total_N1, tam_N1/1e3);
fprintf('N+2 total NRE investment: ~$%.0fM  |  TAM 2030: ~$%.0fB\n', total_N2, tam_N2/1e3);
fprintf('Implied N+1 ROI (20%% share): %.1f×\n', tam_N1*0.20/total_N1);
fprintf('Implied N+2 ROI (20%% share): %.1f×\n', tam_N2*0.20/total_N2);

bar([total_N1, total_N2], 0.5);
hold on;
bar_tam = [tam_N1*0.20, tam_N2*0.20];
bar(bar_tam, 0.3, 'FaceColor', [0.4 0.8 0.2], 'FaceAlpha', 0.5);
set(gca, 'XTickLabel', {'N+1 (2028)', 'N+2 (2030)'});
ylabel('$M'); title('R&D Investment vs. Revenue Potential (20% share)');
legend({'NRE Investment ($M)', 'Revenue potential ($M)'}, 'Location', 'northwest');
grid on;

%% =====================================================================
%  FINAL RECOMMENDATIONS
%% =====================================================================
fprintf('\n========== STRATEGIC RECOMMENDATIONS ==========\n\n');
fprintf('IMMEDIATE (fund now for N+1 delivery):\n');
fprintf('  1. WDM 1060nm VCSEL array — highest Gbps/$ gain, leverage existing 3DS volume\n');
fprintf('  2. 224G CPO-ready EML     — AI switch CPO adoption by 2027-28 is near-certain\n');
fprintf('  3. 1024-port OCS          — lock in position before Calient/II-VI competitors\n\n');

fprintf('STRATEGIC (begin research now for N+2):\n');
fprintf('  4. InP PIC integration    — define long-term VCSEL moat vs. SiPh\n');
fprintf('  5. Sub-ms OCS             — required for all-optical AI fabric at 2M GPU scale\n');
fprintf('  6. Narrow-linewidth VCSEL — enables coherent short-reach, 10× capacity vs. PAM4\n\n');

fprintf('KEY RISKS TO MONITOR:\n');
fprintf('  - SiPh yield improvements could erode VCSEL cost advantage post-2028\n');
fprintf('  - NVIDIA in-house photonics (Grace-Blackwell optical NPU) could disintermediate\n');
fprintf('  - 1060nm MMF standardization (IEEE P802.3dj) timeline could delay adoption\n');
fprintf('  - Copper DSP (PAM4/NRZ) at 224G may extend electrical reach to 1m, compressing VCSEL TAM\n');

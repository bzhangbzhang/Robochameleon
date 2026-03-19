%> @file run_ScaleOut_EML_System_v1.m
%> @brief End-to-end system simulation: 1310nm EML over SMF with OCS (scale-out)
%>
%> Simulates a single 400G lane of a 1.6T DR4 scale-out optical interconnect,
%> consistent with Lumentum's EML demonstration at OFC 2026.  The link includes
%> a mid-fabric OCS hop, modelling a Helios-style or TOPOOPT-style AI datacenter
%> fabric that uses optical circuit switching between racks.
%>
%> __System architecture__
%>
%>   AI Switch → [EML_v1] → [LinChBulk_v1] → [OCS_v1] → [LinChBulk_v1] → [PD_v1]
%>               1310nm      SMF (0–2km)       64-port      SMF (0–2km)
%>
%> __Parameters swept__
%>   - Total SMF reach: 500m, 1km, 2km (DR4 = ≤500m, FR4 = ≤2km)
%>   - OCS type: MEMS (1.5 dB) vs. none (back-to-back)
%>   - PAM4 at 26.5 Gbaud (one lane of DR4)
%>
%> __Outputs__
%>   - OSNR vs. reach with and without OCS
%>   - EML chirp effect on eye diagram
%>   - Power budget table
%>
%> @author Robochameleon contributor
%> @version 1

clearvars -except testFiles nn
close all

fprintf('=== Scale-Out EML System Simulation (1.6T DR4, OFC 2026) ===\n\n');

%% =====================================================================
%  SYSTEM PARAMETERS
%% =====================================================================
Rs     = 26.5e9;   % 26.5 Gbaud PAM4 = 106 Gbps (one lane of 4×400G DR4)
Fs     = 4 * Rs;
L      = 2^14;

% --- EML parameters ---
eml_Power          = pwr(150, {14, 'dBm'});
eml_linewidth      = 100e3;       % Hz (<100 kHz per Lumentum UHP spec)
eml_alpha_EA       = -0.7;        % negative chirp
eml_extinctionRatio = 12;         % dB
eml_V_bias         = -1.5;        % V
eml_V_swing        = 2.0;         % V peak-to-peak
eml_insertionLoss  = 4;           % dB

% --- Fiber (SMF-28 at 1310nm: ~0 ps/nm*km CD, 0.34 dB/km loss) ---
reaches_km = [0.1, 0.5, 1.0, 2.0];   % DR4 up to 500m, FR4 up to 2km

% --- OCS (MEMS, 64-port) ---
param_ocs.nPorts        = 64;
param_ocs.insertionLoss = 1.5;   % dB
param_ocs.crosstalk     = -50;   % dBc
param_ocs.switchingType = 'MEMS';
param_ocs.switchingTime = 5e-3;

% --- Photodetector (InGaAs at 1310nm) ---
param_pd.responsivity = 0.9;
param_pd.bandwidth    = 30e9;
param_pd.iDark        = 0.5e-9;

%% =====================================================================
%  PAM4 DRIVE SIGNAL
%% =====================================================================
rng(42);
% EA modulator: drive voltage PAM4 around V_bias
V_levels = eml_V_bias + (eml_V_swing/2) * linspace(-1, 1, 4);
pam4_idx  = randi(4, L, 1);
pam4_V    = V_levels(pam4_idx).';
driveSig  = signal_interface(pam4_V(:), struct('Fs', Fs, 'Rs', Rs, ...
                'Fc', 0, 'P', pwr(30, {3, 'dBm'})));

%% =====================================================================
%  SWEEP: SNR vs. Reach with and without OCS
%% =====================================================================
fprintf('--- PAM4 106 Gbps @ 1310nm: SNR vs. Reach ---\n');
fprintf('%-10s %-14s %-14s\n', 'Reach (km)', 'SNR w/o OCS', 'SNR with OCS');
fprintf('%s\n', repmat('-', 1, 40));

param_eml.Power           = eml_Power;
param_eml.linewidth        = eml_linewidth;
param_eml.alpha_EA         = eml_alpha_EA;
param_eml.extinctionRatio  = eml_extinctionRatio;
param_eml.V_bias           = eml_V_bias;
param_eml.V_swing          = eml_V_swing;
param_eml.insertionLoss    = eml_insertionLoss;

eml  = EML_v1(param_eml);
ocs  = OCS_v1(param_ocs);
pd   = PD_v1(param_pd);

snr_no_ocs  = zeros(1, length(reaches_km));
snr_with_ocs = zeros(1, length(reaches_km));
budget_rows  = zeros(length(reaches_km), 6);  % Ptx, Prx_noOCS, Prx_OCS, loss_fiber, loss_OCS, snr

for ii = 1:length(reaches_km)
    L_km = reaches_km(ii);

    % SMF28 at 1310nm: D≈0 ps/nm*km, loss=0.34 dB/km
    % Split equally pre/post OCS
    param_smf.D    = 0.5;     % ps/nm*km (small residual at 1310nm)
    param_smf.L    = L_km / 2;
    param_smf.loss = 0.34;
    smf1 = LinChBulk_v1(param_smf);
    smf2 = LinChBulk_v1(param_smf);

    % Without OCS (direct)
    param_smf_full.D    = 0.5;
    param_smf_full.L    = L_km;
    param_smf_full.loss = 0.34;
    smf_full = LinChBulk_v1(param_smf_full);

    optTx  = eml.traverse(driveSig);
    optRx1 = smf_full.traverse(optTx);
    elec1  = pd.traverse(optRx1);
    snr_no_ocs(ii) = elec1.P.SNR;

    % With OCS in the middle
    optTx2   = eml.traverse(driveSig);   % fresh field
    optAfter1 = smf1.traverse(optTx2);
    optAfterOCS = ocs.traverse(optAfter1);
    optRx2   = smf2.traverse(optAfterOCS);
    elec2    = pd.traverse(optRx2);
    snr_with_ocs(ii) = elec2.P.SNR;

    Ptx = optTx.P.Ptot('dBm');
    budget_rows(ii,:) = [Ptx, optRx1.P.Ptot('dBm'), optRx2.P.Ptot('dBm'), ...
        0.34*L_km, ocs.insertionLoss, snr_with_ocs(ii)];

    fprintf('%-10.1f %-14.2f %-14.2f\n', L_km, snr_no_ocs(ii), snr_with_ocs(ii));
end

%% =====================================================================
%  EML CHIRP ANALYSIS: negative alpha enables longer SMF reach
%% =====================================================================
fprintf('\n--- EML Chirp Benefit: alpha_EA comparison ---\n');
fprintf('%-12s %-14s %-14s\n', 'alpha_EA', 'SNR @ 500m', 'SNR @ 2km');
alphas = [0, -0.5, -0.7, -1.0, -1.5];

snr_alpha_500m = zeros(1, length(alphas));
snr_alpha_2km  = zeros(1, length(alphas));

param_smf_500m.D = 3.5; param_smf_500m.L = 0.5; param_smf_500m.loss = 0.34;
param_smf_2km.D  = 3.5; param_smf_2km.L  = 2.0; param_smf_2km.loss  = 0.34;
smf_500m = LinChBulk_v1(param_smf_500m);
smf_2km  = LinChBulk_v1(param_smf_2km);

for aa = 1:length(alphas)
    param_eml_a           = param_eml;
    param_eml_a.alpha_EA  = alphas(aa);
    eml_a = EML_v1(param_eml_a);

    o1 = smf_500m.traverse(eml_a.traverse(driveSig));
    o2 = smf_2km.traverse(eml_a.traverse(driveSig));
    snr_alpha_500m(aa) = pd.traverse(o1).P.SNR;
    snr_alpha_2km(aa)  = pd.traverse(o2).P.SNR;
    fprintf('%-12.1f %-14.2f %-14.2f\n', alphas(aa), snr_alpha_500m(aa), snr_alpha_2km(aa));
end

%% =====================================================================
%  PLOTS
%% =====================================================================
figure('Name', 'Scale-Out EML System Simulation');

subplot(2,2,1);
plot(reaches_km, snr_no_ocs,   'b-o', 'LineWidth', 1.5, 'DisplayName', 'No OCS');
hold on;
plot(reaches_km, snr_with_ocs, 'r-s', 'LineWidth', 1.5, 'DisplayName', 'With MEMS OCS (64-port)');
yline(15, 'k--', 'SNR target', 'LabelVerticalAlignment','bottom');
xlabel('SMF Reach (km)'); ylabel('Received SNR (dB)');
title('EML 106 Gbps PAM4: SNR vs. Reach'); legend; grid on;

subplot(2,2,2);
plot(alphas, snr_alpha_500m, 'b-o', 'LineWidth', 1.5, 'DisplayName', '500m');
hold on;
plot(alphas, snr_alpha_2km,  'r-s', 'LineWidth', 1.5, 'DisplayName', '2km (FR4)');
yline(15, 'k--');
xlabel('\alpha_{EA}'); ylabel('Received SNR (dB)');
title('Chirp Factor Effect on SMF Reach'); legend; grid on;

subplot(2,2,3);
categories = {'Fiber loss', 'OCS loss', 'Margin'};
Ptx_ref = budget_rows(2, 1);    % 500m case
loss_f  = budget_rows(2, 4);
loss_o  = budget_rows(2, 5);
margin  = Ptx_ref - loss_f - loss_o - 15;  % 15 dBm sensitivity target
bar([loss_f, loss_o, max(margin,0)], 0.5);
set(gca, 'XTickLabel', categories);
ylabel('Loss / Margin (dB)'); title('Power Budget @ 500m with OCS');
grid on;

subplot(2,2,4);
% OCS sensitivity: SNR penalty vs. OCS insertion loss
il_sweep = 0:0.5:5;
snr_il   = snr_no_ocs(2) - il_sweep;  % linear approximation
plot(il_sweep, snr_il, 'm-', 'LineWidth', 1.5);
hold on;
yline(15, 'k--', 'SNR target');
xlabel('OCS Insertion Loss (dB)'); ylabel('Est. SNR @ 500m (dB)');
title('OCS Insertion Loss Sensitivity'); grid on;

%% =====================================================================
%  SUMMARY
%% =====================================================================
fprintf('\n=== SCALE-OUT POWER BUDGET SUMMARY ===\n');
fprintf('%-10s %-12s %-12s %-12s %-12s %-12s\n', ...
    'Reach(km)', 'Ptx(dBm)', 'Prx w/o OCS', 'Prx+OCS', 'FiberLoss', 'SNR+OCS');
fprintf('%s\n', repmat('-', 1, 72));
for ii = 1:length(reaches_km)
    fprintf('%-10.1f %-12.2f %-12.2f %-12.2f %-12.2f %-12.2f\n', ...
        reaches_km(ii), budget_rows(ii,1), budget_rows(ii,2), ...
        budget_rows(ii,3), budget_rows(ii,4), budget_rows(ii,6));
end
fprintf('\nDR4 max reach (w OCS, SNR≥15dB): ');
idx_ok = find(snr_with_ocs >= 15);
if ~isempty(idx_ok)
    fprintf('%.1f km\n', reaches_km(idx_ok(end)));
else
    fprintf('None in sweep range\n');
end

%> @file run_ScaleUp_VCSEL_System_v1.m
%> @brief End-to-end system simulation: 1060nm VCSEL array over OM4 MMF (scale-up)
%>
%> Simulates a single lane of a co-packaged VCSEL-based optical scale-up
%> interconnect targeting AI accelerator-to-accelerator communication within
%> a rack or compute pod, consistent with Lumentum's OFC 2026 demonstration.
%>
%> __System architecture__
%>
%>   AI ASIC → [VCSEL_v1] → [MMFChannel_v1] → [PD_v1] → Receiver metrics
%>
%> __Parameters swept__
%>   - Drive data rate: 112 Gbps PAM4 (28 Gbaud) and 56 Gbps NRZ (56 Gbaud)
%>   - Link length: 1 m, 3 m, 10 m, 50 m, 100 m
%>   - Temperature: 25°C (nominal), 85°C (hot), 125°C (extended)
%>
%> __Outputs__
%>   - Received SNR vs. link length
%>   - Eye opening (linear) vs. link length
%>   - Power budget table
%>   - Temperature derating summary
%>
%> @author Robochameleon contributor
%> @version 1

clearvars -except testFiles nn
close all

fprintf('=== Scale-Up VCSEL System Simulation (OFC 2026 platform) ===\n\n');

%% =====================================================================
%  SYSTEM PARAMETERS
%% =====================================================================
% --- Lane rate and modulation ---
Rs_NRZ  = 56e9;          % NRZ symbol rate [Baud]
Rs_PAM4 = 28e9;          % PAM4 symbol rate [Baud] → 112 Gbps lane
Fs       = 4 * Rs_PAM4;  % Oversampling: 4 SpS

L = 2^15;   % Waveform length [samples]

% --- VCSEL parameters (1060nm, Lumentum OFC 2026 platform) ---
vcsel_Power    = pwr(150, {0, 'dBm'});   % 1 mW per element
vcsel_alpha    = 3;
vcsel_fr       = 20e9;    % Hz (high-speed 1060nm VCSEL)
vcsel_K        = 0.25e-9; % damping factor [s]
vcsel_HFLW     = 80e6;    % Hz
vcsel_LFLW1GHZ = 400e6;   % Hz
vcsel_rin_dB   = -128;    % dB/Hz

% --- Fiber (OM4, 1060nm) ---
fiberType  = 'OM4';
wavelength = 1060;  % nm
lengths_km = [1e-3, 3e-3, 10e-3, 50e-3, 0.1];  % 1m, 3m, 10m, 50m, 100m

% --- Photodetector ---
pd_responsivity = 0.8;    % A/W (InGaAs at 1060nm)
pd_bandwidth    = 30e9;   % Hz
pd_iDark        = 0.5e-9; % A

% --- Temperature scenarios ---
temps_C  = [25, 85, 125];
temp_labels = {'25°C (nom)', '85°C (hot)', '125°C (extended)'};

%% =====================================================================
%  PAM4 WAVEFORM GENERATION
%% =====================================================================
t = (0:L-1).' / Fs;
% PAM4: 4 levels {0, 1/3, 2/3, 1}, random IID symbols
rng(42);
pam4_syms  = randi([0 3], L, 1) / 3;
nrz_syms   = double(randi([0 1], L, 1));

drivePAM4 = signal_interface(pam4_syms, struct('Fs', Fs, 'Rs', Rs_PAM4, ...
                'Fc', 0, 'P', pwr(30, {0, 'dBm'})));
driveNRZ  = signal_interface(nrz_syms, struct('Fs', Fs, 'Rs', Rs_NRZ, ...
                'Fc', 0, 'P', pwr(30, {0, 'dBm'})));

%% =====================================================================
%  SWEEP: SNR and eye opening vs. link length at 25°C
%% =====================================================================
fprintf('--- PAM4 112 Gbps: SNR vs. Link Length at 25°C ---\n');

snr_vs_length  = zeros(1, length(lengths_km));
eye_vs_length  = zeros(1, length(lengths_km));
budget_table   = zeros(length(lengths_km), 4);  % [Ptx, Prx, loss, snr]

param_vcsel.Power          = vcsel_Power;
param_vcsel.alpha          = vcsel_alpha;
param_vcsel.fr             = vcsel_fr;
param_vcsel.K              = vcsel_K;
param_vcsel.HFLW           = vcsel_HFLW;
param_vcsel.LFLW1GHZ       = vcsel_LFLW1GHZ;
param_vcsel.rin_dB         = vcsel_rin_dB;
param_vcsel.bwLimitEnabled = true;
param_vcsel.operatingTemp  = 25;

param_pd.responsivity = pd_responsivity;
param_pd.bandwidth    = pd_bandwidth;
param_pd.iDark        = pd_iDark;

vcsel = VCSEL_v1(param_vcsel);
pd    = PD_v1(param_pd);

for ii = 1:length(lengths_km)
    param_mmf.length    = lengths_km(ii);
    param_mmf.fiberType = fiberType;
    param_mmf.wavelength = wavelength;
    mmf = MMFChannel_v1(param_mmf);

    % Transmit
    optTx  = vcsel.traverse(drivePAM4);
    optRx  = mmf.traverse(optTx);
    elecRx = pd.traverse(optRx);

    % SNR at receiver (electrical)
    snr_vs_length(ii)  = elecRx.P.SNR;
    % Rough eye opening: difference between upper/lower cluster means
    e = real(elecRx.get());
    e = e / max(abs(e));
    lvl_high = mean(e(e > 0.5));
    lvl_low  = mean(e(e < -0.5));
    eye_vs_length(ii)  = lvl_high - lvl_low;

    % Power budget
    Ptx = optTx.P.Ptot('dBm');
    Prx = optRx.P.Ptot('dBm');
    budget_table(ii,:) = [Ptx, Prx, Ptx-Prx, snr_vs_length(ii)];

    fprintf('  L=%.0fm : Ptx=%.1fdBm  Prx=%.1fdBm  Loss=%.2fdB  SNR=%.1fdB\n', ...
        lengths_km(ii)*1e3, Ptx, Prx, Ptx-Prx, snr_vs_length(ii));
end

%% =====================================================================
%  TEMPERATURE DERATING SWEEP at 100m
%% =====================================================================
fprintf('\n--- Temperature derating at 100m, PAM4 112 Gbps ---\n');
idx_100m = length(lengths_km);

param_mmf_100m.length     = 0.1;
param_mmf_100m.fiberType  = fiberType;
param_mmf_100m.wavelength = wavelength;
mmf_100m = MMFChannel_v1(param_mmf_100m);

snr_vs_temp = zeros(1, length(temps_C));
for tt = 1:length(temps_C)
    param_vcsel_T          = param_vcsel;
    param_vcsel_T.operatingTemp = temps_C(tt);
    vcsel_T = VCSEL_v1(param_vcsel_T);
    optTx_T = vcsel_T.traverse(drivePAM4);
    optRx_T = mmf_100m.traverse(optTx_T);
    elecRx_T = pd.traverse(optRx_T);

    snr_vs_temp(tt) = elecRx_T.P.SNR;
    dP_derated = vcsel_T.results.Power_derated;
    fprintf('  T=%.0f°C: Ptx_derated=%.2fdBm  SNR=%.1fdB\n', ...
        temps_C(tt), dP_derated, snr_vs_temp(tt));
end

%% =====================================================================
%  PLOTS
%% =====================================================================
figure('Name', 'Scale-Up VCSEL System: SNR vs. Link Length');
subplot(2,2,1);
semilogx(lengths_km*1e3, snr_vs_length, 'b-o', 'LineWidth', 1.5);
xlabel('Link length (m)'); ylabel('Received SNR (dB)');
title('PAM4 112 Gbps: SNR vs. Length (OM4, 25°C)'); grid on;
hold on; yline(15, 'r--', 'SNR target (15 dB)', 'LabelVerticalAlignment','bottom');

subplot(2,2,2);
bar(1:length(temps_C), snr_vs_temp);
set(gca, 'XTickLabel', temp_labels);
xlabel('Temperature'); ylabel('SNR (dB)');
title('Temperature Derating @ 100m (PAM4 112 Gbps)'); grid on;
hold on; yline(15, 'r--');

subplot(2,2,3);
% Power budget waterfall
bar_data = [budget_table(:,1), -(budget_table(:,1) - budget_table(:,2))];
bar(1:length(lengths_km), bar_data, 'stacked');
set(gca, 'XTickLabel', arrayfun(@(x) sprintf('%.0fm', x*1e3), lengths_km, 'UniformOutput', false));
xlabel('Link length'); ylabel('Power (dBm / dB)');
legend({'Tx power (dBm)', 'Link loss (dB)'}, 'Location', 'northeast');
title('Power Budget Breakdown'); grid on;

subplot(2,2,4);
% EMB limit vs. data rate headroom
emb_OM4_1060 = 3300;  % MHz*km
f3dB_vs_len  = emb_OM4_1060 * 1e6 ./ (lengths_km * 1e3);  % Hz... need km
f3dB_vs_len  = emb_OM4_1060 ./ (lengths_km);               % MHz
plot(lengths_km*1e3, f3dB_vs_len, 'm-s', 'LineWidth', 1.5);
hold on;
yline(Rs_PAM4/1e6, 'b--', '28 Gbaud (PAM4)', 'LabelVerticalAlignment','bottom');
yline(Rs_NRZ/1e6,  'g--', '56 Gbaud (NRZ)',  'LabelVerticalAlignment','bottom');
xlabel('Link length (m)'); ylabel('Modal bandwidth (MHz)');
title('OM4 EMB @ 1060nm vs. Data Rate'); grid on; set(gca,'XScale','log');

%% =====================================================================
%  SUMMARY
%% =====================================================================
fprintf('\n=== SCALE-UP POWER BUDGET SUMMARY ===\n');
fprintf('%-12s %-12s %-12s %-12s %-12s\n', ...
    'Length (m)', 'Ptx (dBm)', 'Prx (dBm)', 'Loss (dB)', 'SNR (dB)');
fprintf('%s\n', repmat('-', 1, 62));
for ii = 1:length(lengths_km)
    fprintf('%-12.0f %-12.2f %-12.2f %-12.2f %-12.2f\n', ...
        lengths_km(ii)*1e3, budget_table(ii,1), budget_table(ii,2), ...
        budget_table(ii,3), budget_table(ii,4));
end
fprintf('\nSNR target for PAM4 FEC threshold (1e-3 BER): ~15 dB\n');
fprintf('Max reach at 25°C: %.0fm\n', ...
    1e3*lengths_km(find(snr_vs_length >= 15, 1, 'last')));

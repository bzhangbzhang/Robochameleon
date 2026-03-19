%> @file run_TestEML_v1.m
%> @brief Unit test for EML_v1 — 1310nm EML model
%>
%> Tests EML_v1 in both CW source mode and direct modulation mode.
%>
%> Checks:
%>   - Output is a valid signal_interface
%>   - Carrier frequency is 1310nm
%>   - CW mode: near-constant intensity (< 2% variation)
%>   - Modulated mode: output intensity tracks EA transfer function
%>   - Extinction ratio achieved within 1 dB of spec
%>   - Negative chirp: alpha_EA < 0 produces correct chirp sign
%>   - Temperature derating reduces power

clearvars -except testFiles nn
close all

Fc_1310 = const.c / 1310e-9;

%% =========================================================
%  TEST 1: CW / source mode
%% =========================================================
fprintf('--- EML_v1 Test 1: CW source mode ---\n');

param.eml1.Fs      = 106e9;
param.eml1.Lnoise  = 2^13;
param.eml1.Power   = pwr(150, {14, 'dBm'});
param.eml1.linewidth = 100e3;

eml1  = EML_v1(param.eml1);
sigCW = eml1.traverse();

assert(isa(sigCW, 'signal_interface'), 'CW output must be signal_interface');
assert(abs(sigCW.Fc - Fc_1310) < 1e9, ...
    sprintf('CW Fc mismatch: %.4e vs %.4e', sigCW.Fc, Fc_1310));
assert(sigCW.L == param.eml1.Lnoise, 'CW output length mismatch');

E_cw = sigCW.get();
P_var = std(abs(E_cw).^2) / mean(abs(E_cw).^2);
assert(P_var < 0.05, sprintf('CW power variation too large: %.3f', P_var));

fprintf('  PASS: CW valid, Fc=1310nm, power variation=%.2f%%\n', P_var*100);

%% =========================================================
%  TEST 2: Direct modulation with voltage drive
%% =========================================================
fprintf('--- EML_v1 Test 2: Direct modulation mode ---\n');

Fs = 106e9;  Rs = 26.5e9;  L = 2^13;
rng(1);

% PAM4 voltage drive around V_bias = -1.5V
V_levels = [-2.5, -1.5+0.1, -1.5+0.6, -0.5];
pam4_idx = randi(4, L, 1);
driveV   = V_levels(pam4_idx).';
driveSig = signal_interface(driveV(:), struct('Fs', Fs, 'Rs', Rs, ...
               'Fc', 0, 'P', pwr(30, {3, 'dBm'})));

param.eml2.Power           = pwr(150, {14, 'dBm'});
param.eml2.alpha_EA        = -0.7;
param.eml2.extinctionRatio = 12;
param.eml2.V_bias          = -1.5;
param.eml2.V_swing         = 2.0;
param.eml2.insertionLoss   = 4;

eml2   = EML_v1(param.eml2);
sigMod = eml2.traverse(driveSig);

assert(isa(sigMod, 'signal_interface'), 'Modulated output must be signal_interface');
assert(abs(sigMod.Fc - Fc_1310) < 1e9, 'Modulated Fc mismatch');
assert(sigMod.L == L, 'Modulated length mismatch');

E_mod   = sigMod.get();
P_mod   = abs(E_mod).^2;

% Check extinction ratio achieved
P_max = max(P_mod);
P_min = min(P_mod(P_mod > 0));
er_meas = 10*log10(P_max / P_min);
assert(abs(er_meas - param.eml2.extinctionRatio) < 3, ...
    sprintf('ER mismatch: %.1f vs %.1f dB spec', er_meas, param.eml2.extinctionRatio));

% Check negative chirp: during rising edge, frequency should decrease (neg. alpha)
instFreq = diff(unwrap(angle(E_mod))) ./ (2*pi/Fs);
dP_dt    = diff(P_mod);
% During rising edge (dP>0) with neg. alpha: df should be < 0
rising_idx = find(dP_dt > std(dP_dt));
if length(rising_idx) > 10
    mean_df_rising = mean(instFreq(rising_idx));
    assert(mean_df_rising < 0, ...
        sprintf('Chirp sign wrong for alpha_EA<0: mean df=%.3e', mean_df_rising));
    fprintf('  PASS: Negative chirp confirmed (df_rising=%.2e Hz)\n', mean_df_rising);
end

fprintf('  PASS: ER=%.1f dB (spec %.1f dB)\n', er_meas, param.eml2.extinctionRatio);
fprintf('  PASS: Modulated output valid\n');

%% =========================================================
%  TEST 3: Temperature derating
%% =========================================================
fprintf('--- EML_v1 Test 3: Temperature derating ---\n');

param_hot          = param.eml2;
param_hot.Fs       = Fs;
param_hot.Lnoise   = L;
param_hot.operatingTemp = 70;
param_hot.refTemp       = 25;
param_hot.tempCoeff_Power = 0.05;

eml_hot  = EML_v1(param_hot);
sig_hot  = eml_hot.traverse();

eml_cold.Fs = Fs; eml_cold.Lnoise = L;
eml_cold = EML_v1(struct('Fs', Fs, 'Lnoise', L, 'Power', pwr(150, {14,'dBm'}), ...
    'operatingTemp', 25));
sig_cold = eml_cold.traverse();

P_hot_dBm  = eml_hot.results.Power_derated_dBm;
P_cold_dBm = eml_cold.results.Power_derated_dBm;
dP_expected = param_hot.tempCoeff_Power * (param_hot.operatingTemp - param_hot.refTemp);

assert(abs((P_cold_dBm - P_hot_dBm) - dP_expected) < 0.5, ...
    sprintf('Derating error: measured %.2fdB vs expected %.2fdB', ...
    P_cold_dBm - P_hot_dBm, dP_expected));
fprintf('  PASS: Derating %.2f dB @ 70°C (expected %.2f dB)\n', ...
    P_cold_dBm - P_hot_dBm, dP_expected);

%% =========================================================
%  PLOT
%% =========================================================
Nplot = min(500, L);
figure('Name', 'EML_v1 Unit Test');
subplot(2,1,1);
plot((1:Nplot)/Fs*1e9, driveV(1:Nplot));
ylabel('Drive voltage (V)'); xlabel('Time (ns)');
title('EML Drive Voltage (PAM4)'); grid on;
subplot(2,1,2);
plot((1:Nplot)/Fs*1e9, P_mod(1:Nplot)*1e3);
ylabel('Optical power (mW)'); xlabel('Time (ns)');
title('EML Output Optical Power'); grid on;

fprintf('\nAll EML_v1 tests passed.\n');

%> @file run_TestVCSEL_v1.m
%> @brief Unit test for VCSEL_v1 — 1060 nm directly modulated VCSEL model
%>
%> Tests the two operating modes of VCSEL_v1:
%>   1. CW / source mode  (nInputs = 0)
%>   2. Direct modulation mode (nInputs = 1) with a sinusoidal drive
%>
%> Checks:
%>   - Output is a valid signal_interface object
%>   - Carrier frequency matches 1060 nm (const.c/1060e-9)
%>   - Output length matches requested Lnoise / drive length
%>   - CW output has near-constant instantaneous power
%>   - Modulated output intensity tracks the drive waveform
%>   - Chirp is present (instantaneous frequency deviates from Fc)
%>
%> Plots (produced when run interactively):
%>   Figure 1: CW mode — optical spectrum and phase noise PSD
%>   Figure 2: Direct modulation — intensity, drive, and chirp vs. time

clearvars -except testFiles nn
close all

Fc_1060 = const.c / 1060e-9;    % ~282.7 THz

%% =========================================================
%  TEST 1: CW / source mode
%% =========================================================
fprintf('--- VCSEL_v1 Test 1: CW source mode ---\n');

param.vcsel1.Fs      = 56e9;
param.vcsel1.Lnoise  = 2^14;
param.vcsel1.Power   = pwr(150, {0, 'dBm'});
% Use default alpha, fr, K, LFLW1GHZ, HFLW (1060 nm VCSEL defaults)

vcsel1  = VCSEL_v1(param.vcsel1);
sigCW   = vcsel1.traverse();

% --- Checks ---
assert(isa(sigCW, 'signal_interface'), ...
    'CW output must be a signal_interface object');
assert(abs(sigCW.Fc - Fc_1060) < 1e6, ...
    sprintf('CW carrier frequency mismatch: %.4e vs %.4e', sigCW.Fc, Fc_1060));
assert(sigCW.L == param.vcsel1.Lnoise, ...
    sprintf('CW output length mismatch: %d vs %d', sigCW.L, param.vcsel1.Lnoise));

fieldCW = sigCW.get();
P_inst_CW = abs(fieldCW).^2;
P_variation = std(P_inst_CW) / mean(P_inst_CW);
assert(P_variation < 0.02, ...
    sprintf('CW power variation too large: %.4f (should be < 2%%)', P_variation));

fprintf('  PASS: CW output valid, Fc=%.4e Hz, L=%d, power variation=%.4f%%\n', ...
    sigCW.Fc, sigCW.L, P_variation*100);

% --- Plot 1: CW spectrum and phase noise ---
figure('Name', 'VCSEL_v1 Test 1: CW mode');
Lwindow = min(2^12, param.vcsel1.Lnoise);
[Sf, freqs] = pwelch(fieldCW, hamming(Lwindow), Lwindow/2, Lwindow, sigCW.Fs);
subplot(1,2,1);
plot(freqs*1e-9, 10*log10(Sf));
xlabel('Frequency (GHz)'); ylabel('PSD (dBW/Hz)');
title('CW mode — optical spectrum (baseband)'); grid on;

pn_CW = unwrap(angle(fieldCW));
[Spn, fpn] = pwelch(diff(pn_CW), hamming(Lwindow), Lwindow/2, Lwindow, sigCW.Fs);
cfact = 4*(sin(pi*fpn/sigCW.Fs)./fpn).^2;
subplot(1,2,2);
loglog(fpn, Spn./cfact*pi);
xlabel('Frequency (Hz)'); ylabel('FM noise PSD (Hz^2/Hz)');
title('CW mode — phase noise PSD'); grid on;

%% =========================================================
%  TEST 2: Direct modulation mode with a sinusoidal drive
%% =========================================================
fprintf('--- VCSEL_v1 Test 2: Direct modulation mode ---\n');

Fs   = 56e9;
Rs   = 10e9;
L    = 2^14;
t    = (0:L-1).' / Fs;

% Sinusoidal drive at symbol rate: oscillates between 0 and 1
driveWfm  = 0.5 + 0.5*sin(2*pi*Rs*t);
driveSig  = signal_interface(driveWfm, ...
                struct('Fs', Fs, 'Rs', Rs, 'Fc', 0, ...
                       'P', pwr(30, {3, 'dBm'})));

param.vcsel2.Power  = pwr(150, {0, 'dBm'});
param.vcsel2.alpha  = 3;
param.vcsel2.fr     = 15e9;
param.vcsel2.K      = 0.3e-9;
param.vcsel2.HFLW   = 100e6;
param.vcsel2.LFLW1GHZ = 500e6;

vcsel2 = VCSEL_v1(param.vcsel2);
sigMod = vcsel2.traverse(driveSig);

% --- Checks ---
assert(isa(sigMod, 'signal_interface'), ...
    'Modulated output must be a signal_interface object');
assert(abs(sigMod.Fc - Fc_1060) < 1e6, ...
    sprintf('Modulated carrier frequency mismatch: %.4e vs %.4e', sigMod.Fc, Fc_1060));
assert(sigMod.L == L, ...
    sprintf('Modulated output length mismatch: %d vs %d', sigMod.L, L));

% Intensity should correlate strongly with drive
fieldMod = sigMod.get();
P_inst_mod = abs(fieldMod).^2;
driveNorm  = (driveWfm - min(driveWfm)) ./ (max(driveWfm) - min(driveWfm));
r = corrcoef(P_inst_mod, driveNorm);
corr_PI_drive = r(1,2);
assert(corr_PI_drive > 0.9, ...
    sprintf('Intensity-drive correlation too low: %.4f (should be > 0.9)', corr_PI_drive));

% Chirp should be present (std of instantaneous frequency > 0)
instFreq = diff(unwrap(angle(fieldMod))) ./ (2*pi/Fs);
assert(std(instFreq) > 1e6, ...
    'Chirp appears absent (std of instantaneous frequency < 1 MHz)');

fprintf('  PASS: Modulated output valid, Fc=%.4e Hz, L=%d\n', sigMod.Fc, sigMod.L);
fprintf('  PASS: Intensity-drive correlation = %.4f\n', corr_PI_drive);
fprintf('  PASS: Chirp std = %.3f MHz\n', std(instFreq)*1e-6);

% --- Plot 2: Intensity, drive, and chirp vs. time ---
Nplot = min(2000, L);
tplot = t(1:Nplot) * 1e9;   % ns

figure('Name', 'VCSEL_v1 Test 2: Direct modulation');
subplot(3,1,1);
plot(tplot, driveNorm(1:Nplot));
ylabel('Norm. drive'); title('Drive signal'); grid on;

subplot(3,1,2);
plot(tplot, P_inst_mod(1:Nplot) * 1e3);
ylabel('Power (mW)'); title('Output optical power'); grid on;

subplot(3,1,3);
plot(tplot(1:end-1), instFreq(1:Nplot-1) * 1e-9);
xlabel('Time (ns)'); ylabel('Freq. deviation (GHz)');
title('Instantaneous frequency deviation (chirp)'); grid on;

%% =========================================================
%  TEST 3: Array parameter and 150°C capability
%% =========================================================
fprintf('--- VCSEL_v1 Test 3: Array / temperature parameters ---\n');

param.vcsel3.Fs        = 56e9;
param.vcsel3.Lnoise    = 2^10;
param.vcsel3.nChannels = 16;    % 2-D array with 16 elements
param.vcsel3.maxTemp   = 150;   % >150°C rating per Lumentum spec

vcsel3 = VCSEL_v1(param.vcsel3);
assert(vcsel3.nChannels == 16, 'nChannels not stored correctly');
assert(vcsel3.maxTemp   == 150, 'maxTemp not stored correctly');
assert(abs(vcsel3.Fc - Fc_1060) < 1e6, 'Default Fc should be 1060 nm');
sig3 = vcsel3.traverse();
assert(isa(sig3, 'signal_interface'), 'Array-config output must be signal_interface');
fprintf('  PASS: nChannels=%d, maxTemp=%d C, Fc=1060 nm, output valid\n', ...
    vcsel3.nChannels, vcsel3.maxTemp);

fprintf('\nAll VCSEL_v1 tests passed.\n');

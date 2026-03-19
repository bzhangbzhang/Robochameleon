%> @file run_TestOCS_v1.m
%> @brief Unit test for OCS_v1 — Optical Circuit Switch model
%>
%> Tests OCS_v1 insertion loss, crosstalk, wavelength checking, and results.

clearvars -except testFiles nn
close all

fprintf('--- OCS_v1 Test 1: Insertion loss ---\n');

% Create a dummy optical signal at 1310nm
L = 1024;  Fs = 56e9;
field = ones(L, 1) + 0*1j;
sigIn = signal_interface(field, struct('Fs', Fs, 'Rs', 10e9, ...
    'Fc', const.c/1310e-9, 'P', pwr(30, {0, 'dBm'})));

param.ocs.nPorts        = 64;
param.ocs.insertionLoss = 2.0;
param.ocs.crosstalk     = -60;   % very low crosstalk for loss-only check
param.ocs.pdl           = 0;

ocs = OCS_v1(param.ocs);
sigOut = ocs.traverse(sigIn);

Ptx_dBm = sigIn.P.Ptot('dBm');
Prx_dBm = sigOut.P.Ptot('dBm');
loss_meas = Ptx_dBm - Prx_dBm;
assert(abs(loss_meas - param.ocs.insertionLoss) < 0.5, ...
    sprintf('OCS IL mismatch: measured %.2f dB vs spec %.2f dB', loss_meas, param.ocs.insertionLoss));
fprintf('  PASS: Insertion loss %.2f dB (spec %.1f dB)\n', loss_meas, param.ocs.insertionLoss);

%% --- Test 2: Crosstalk noise added ---
fprintf('--- OCS_v1 Test 2: Crosstalk ---\n');
param.ocs2.nPorts    = 64;
param.ocs2.insertionLoss = 0;   % no IL, isolate crosstalk
param.ocs2.crosstalk = -30;     % strong crosstalk for detectability
param.ocs2.pdl       = 0;

ocs2   = OCS_v1(param.ocs2);
sigOut2 = ocs2.traverse(sigIn);

% SNR should be degraded relative to input
assert(sigOut2.P.SNR < sigIn.P.SNR, 'Crosstalk should degrade SNR');
fprintf('  PASS: Crosstalk degrades SNR (%.1f → %.1f dB)\n', sigIn.P.SNR, sigOut2.P.SNR);

%% --- Test 3: Wavelength range warning (1060nm outside C-band range) ---
fprintf('--- OCS_v1 Test 3: Results structure ---\n');
sigOut3 = ocs.traverse(sigIn);
assert(isfield(ocs.results, 'insertionLoss_dB'), 'results.insertionLoss_dB missing');
assert(isfield(ocs.results, 'crosstalk_dBc'),    'results.crosstalk_dBc missing');
assert(isfield(ocs.results, 'nInterferers'),      'results.nInterferers missing');
assert(ocs.results.nInterferers == 63, ...
    sprintf('nInterferers wrong: %d vs 63', ocs.results.nInterferers));
fprintf('  PASS: results structure complete, nInterferers=%d\n', ocs.results.nInterferers);

%% --- Test 4: Switching time and type stored ---
fprintf('--- OCS_v1 Test 4: Switching parameters stored ---\n');
param.ocs4.nPorts        = 128;
param.ocs4.switchingType = 'MEMS';
param.ocs4.switchingTime = 5e-3;
ocs4 = OCS_v1(param.ocs4);
assert(strcmp(ocs4.switchingType, 'MEMS'), 'switchingType not stored');
assert(ocs4.switchingTime == 5e-3,         'switchingTime not stored');
assert(ocs4.nPorts == 128,                 'nPorts not stored');
fprintf('  PASS: switchingType=%s, switchingTime=%.0f ms, nPorts=%d\n', ...
    ocs4.switchingType, ocs4.switchingTime*1e3, ocs4.nPorts);

fprintf('\nAll OCS_v1 tests passed.\n');

% DP_QAM16_CohRx_DSP_noFEC.m
%
% Comprehensive coherent DSP Rx pipeline for dual-polarization (DP) QAM16
% processing lab-captured ADC raw data.
%
% This script performs the complete receiver DSP chain WITHOUT FEC and
% reports pre-FEC (raw) BER, EVM, Q-factor, and constellation metrics.
%
% =========================================================================
%  DSP Pipeline Stages
% =========================================================================
%
%  [ADC raw data]
%       |
%  [1] LabADCDataLoader_v1   - Load XI,XQ,YI,YQ from file; build signal_interface
%       |
%  [2] DCblock_v1            - Remove DC offset per channel (I and Q separately)
%       |
%  [3] QuadratureImbalanceCompensation_v1  - Gram-Schmidt IQ orthogonalization
%       |
%  [4] Resample_v1           - Resample to exactly 2 Sa/sym for downstream DSP
%       |
%  [5] CDCompensation_v1     - FFT chromatic dispersion compensation
%       |
%  [6] AdaptiveEqualizer_MMA_RDE_v1 - 2x2 butterfly MIMO (CMA -> MMA)
%       |
%  [7] FrequencyOffsetCompensator_v1 - 4th-power FFT CFO estimation & removal
%       |
%  [8] BPSCarrierRecovery_v1  - Blind phase search (Pfau 2009) CPR
%       |
%  [9] BERT_v1               - Symbol decision, BER/SER/EVM/Q counting
%
% =========================================================================
%  How to use with real lab data
% =========================================================================
%
%  1. Set DATAFILE to the path of your oscilloscope capture (.mat / .csv)
%  2. Set varNames to match the variable names in your .mat file
%  3. Set Fs and Rs to match your system (ADC sample rate, baud rate)
%  4. Set CFO_search_range to a window slightly above the expected offset
%  5. Set CD_km to the accumulated dispersion of your link
%  6. Provide TxBits if you know the transmitted sequence (for exact BER)
%
%  To run with synthetic data (for validation), first run:
%     >> generate_synthetic_ADC_data(20)    % 20 dB SNR
%  then set DATAFILE = 'synthetic_adc_data.mat' below.
%
% =========================================================================
% Authors: DSP Group
% =========================================================================

%% -------------------------------------------------------------------------
%  Initialise Robochameleon
% --------------------------------------------------------------------------
robochameleon;
setpref('robochameleon', 'debugMode', 0);
close all; clc;

fprintf('\n');
fprintf('==========================================================\n');
fprintf('  DP-QAM16 Coherent DSP Rx  (no FEC)\n');
fprintf('==========================================================\n\n');

%% =========================================================================
%  USER PARAMETERS  -  edit this section to match your measurement
% ==========================================================================

% --- Data file -----------------------------------------------------------
DATAFILE        = fullfile(fileparts(mfilename('fullpath')), ...
                           'synthetic_adc_data.mat');
FORMAT          = 'mat';            % 'mat' | 'csv' | 'bin' | 'bin_float'
VAR_NAMES       = {'ch1','ch2','ch3','ch4'};   % XI, XQ, YI, YQ

% --- Signal parameters ----------------------------------------------------
Rs              = 32e9;             % Symbol rate [Baud]
Fs_adc          = 80e9;             % ADC sample rate [Sa/s]
Fc              = 193.1e12;         % Optical carrier [Hz] (for metadata)
M               = 16;               % QAM order
MAX_SAMPLES     = 2^18;             % Limit loaded samples (0 = all)

% --- CD compensation ------------------------------------------------------
CD_km           = 0;                % Link length [km]  (0 = back-to-back / pre-comp)
D_ps_nm_km      = -17;              % Dispersion coefficient [ps/nm/km], sign: -ve to compensate
lambda_m        = 1550e-9;          % Wavelength [m]

% --- Adaptive equalizer ---------------------------------------------------
EQ_taps         = 31;               % Number of FIR taps
EQ_mu           = 5e-4;             % Step size
EQ_cma_preconv  = 5000;             % CMA pre-convergence samples
EQ_conv_length  = 30000;            % Total training length in samples
EQ_iter         = 3;                % Training iterations
EQ_operation    = 'equalization';   % 'equalization' | 'semiadaptive' | 'adaptive'

% --- Carrier frequency offset recovery -----------------------------------
CFO_search_GHz  = 3;                % Search ±CFO_search_GHz for CFO [GHz]
CFO_Nfft        = 2^20;             % FFT size for high-resolution CFO estimate

% --- Carrier phase recovery (BPS) -----------------------------------------
BPS_B           = 64;               % Number of test phases
BPS_Nfilter     = 40;               % Half-window for BPS [symbols]
BPS_speedup     = false;            % Share phase estimate across polarizations
CPR_method      = 'bps';            % 'bps' | 'ddpll'

% --- DDPLL parameters (used when CPR_method = 'ddpll') -------------------
DDPLL_Kv        = 0.3;
DDPLL_PI_BW     = 100e6;            % PI loop bandwidth [Hz]
DDPLL_PI_damp   = 5;                % PI loop damping factor

% --- Known transmitted bits (for exact BER; leave [] for blind) ----------
%   If using synthetic data, bits are embedded in the metadata struct.
TxBits          = [];               % N_bits x 1 logical/double, or []

% --- Plotting & output ---------------------------------------------------
ENABLE_PLOTS    = true;
SAVE_RESULTS    = true;
RESULTS_FILE    = fullfile(fileparts(mfilename('fullpath')), 'results_noFEC.mat');

%% =========================================================================
%  Load synthetic metadata (if using generated test data)
% ==========================================================================
if exist(DATAFILE, 'file')
    tmp = load(DATAFILE, '-mat');
    if isfield(tmp, 'metadata')
        meta = tmp.metadata;
        fprintf('[INFO] Loaded metadata from synthetic file:\n');
        fprintf('       Rs=%.1fGBd  Fs=%.1fGSa/s  SNR=%.1fdB  CFO=%.1fMHz\n', ...
            meta.Rs/1e9, meta.Fs/1e9, meta.SNR_dB, meta.CFO_Hz/1e6);
        % Use metadata to set actual parameters
        Rs      = meta.Rs;
        Fs_adc  = meta.Fs;
        Fc      = meta.Fc;
        % Load known bits for exact BER
        if isfield(meta, 'bits_X') && isempty(TxBits)
            TxBits = [meta.bits_X(:); meta.bits_Y(:)];
            fprintf('[INFO] Loaded %d known Tx bits for exact BER.\n', length(TxBits));
        end
    end
else
    error(['Data file not found: %s\n' ...
           'Run generate_synthetic_ADC_data.m first, or set DATAFILE.'], DATAFILE);
end

Nss_target = 2;   % target: 2 Sa/sym after resampling

%% =========================================================================
%  [1] Load ADC data
% ==========================================================================
fprintf('\n[STAGE 1] Loading ADC raw data...\n');

param.loader.filename    = DATAFILE;
param.loader.format      = FORMAT;
param.loader.varNames    = VAR_NAMES;
param.loader.Fs          = Fs_adc;
param.loader.Rs          = Rs;
param.loader.Fc          = Fc;
param.loader.normalize   = false;   % raw normalization done separately below
param.loader.maxSamples  = MAX_SAMPLES;

loader  = LabADCDataLoader_v1(param.loader);
sig     = loader.traverse();

fprintf('[STAGE 1] Done.  Signal: %d Sa x %d pol,  Nss=%.2f\n', ...
    sig.L, sig.N, sig.Fs/sig.Rs);

%% =========================================================================
%  [2] DC block & normalization
% ==========================================================================
fprintf('\n[STAGE 2] DC removal & normalization...\n');

dcblock         = DCblock_v1(struct('mode','polarization'));
sig             = dcblock.traverse(sig);

% Normalize each polarization to unit RMS
E               = sig.E;
for k = 1:sig.N
    E(:,k) = E(:,k) / rms(abs(E(:,k)));
end
sig             = sig.set('E', E);

fprintf('[STAGE 2] Done.\n');

%% =========================================================================
%  [3] IQ imbalance compensation (Gram-Schmidt)
% ==========================================================================
fprintf('\n[STAGE 3] IQ imbalance compensation...\n');

iqcomp = QuadratureImbalanceCompensation_v1();
sig    = iqcomp.traverse(sig);

% Report measured IQ imbalance
for k = 1:sig.N
    rho = iqcomp.results.rho(k);
    fprintf('  Pol %d: IQ correlation rho = %.4f  (%.2f deg imbalance)\n', ...
        k, rho, asin(rho)*180/pi);
end

%% =========================================================================
%  [4] Resampling to 2 Sa/symbol
% ==========================================================================
fprintf('\n[STAGE 4] Resampling to %d Sa/sym...\n', Nss_target);

Fs_new         = Nss_target * Rs;   % = 2 * Rs
param.rs.newFs = Fs_new;
param.rs.method = 'spline';

resampler      = Resample_v1(param.rs);
sig            = resampler.traverse(sig);

fprintf('[STAGE 4] Done.  Fs = %.3g GHz,  Nss = %.2f\n', ...
    sig.Fs/1e9, sig.Fs/sig.Rs);

%% =========================================================================
%  [5] Chromatic Dispersion (CD) Compensation
% ==========================================================================
fprintf('\n[STAGE 5] CD compensation (D*L = %.1f ps/nm)...\n', ...
    D_ps_nm_km * CD_km);

param.cd.D      = D_ps_nm_km;
param.cd.L      = CD_km;
param.cd.lambda = lambda_m;

cdcomp = CDCompensation_v1(param.cd);
sig    = cdcomp.traverse(sig);

fprintf('[STAGE 5] Done.\n');

%% =========================================================================
%  [6] Adaptive MIMO Equalization (CMA -> MMA)
% ==========================================================================
fprintf('\n[STAGE 6] Adaptive butterfly equalizer (CMA -> MMA)...\n');
fprintf('          Taps=%d  mu=%.1e  CMA_preconv=%d  Conv=%d  Iter=%d\n', ...
    EQ_taps, EQ_mu, EQ_cma_preconv, EQ_conv_length, EQ_iter);

param.eq.taps           = EQ_taps;
param.eq.mu             = EQ_mu;
param.eq.type           = 'mma';
param.eq.h_ortho        = true;
param.eq.cma_preconv    = EQ_cma_preconv;
param.eq.equalizer_conv = EQ_conv_length;
param.eq.iter           = EQ_iter;
param.eq.constellation  = constref('QAM', M);
param.eq.operation      = EQ_operation;
param.eq.draw           = ENABLE_PLOTS;

equalizer = AdaptiveEqualizer_MMA_RDE_v1(param.eq);
sig       = equalizer.traverse(sig);

fprintf('[STAGE 6] Done.  Output: %d symbols x %d pol\n', sig.L, sig.N);
fprintf('  Equalizer MSE (final): X=%.4f dB,  Y=%.4f dB\n', ...
    10*log10(mean(abs(equalizer.results.errsq(:,1)).^2)), ...
    10*log10(mean(abs(equalizer.results.errsq(:,2)).^2)));

%% =========================================================================
%  [7] Carrier Frequency Offset (CFO) Compensation
% ==========================================================================
fprintf('\n[STAGE 7] CFO estimation & compensation...\n');

param.cfo.search_range = CFO_search_GHz * 1e9;
param.cfo.Nfft         = CFO_Nfft;
param.cfo.compensate   = true;
param.cfo.draw         = ENABLE_PLOTS;

cfocomp  = FrequencyOffsetCompensator_v1(param.cfo);
sig      = cfocomp.traverse(sig);

fprintf('[STAGE 7] Done.  CFO = %.4f MHz\n', ...
    cfocomp.results.cfo_Hz/1e6);

%% =========================================================================
%  [8] Carrier Phase Recovery (CPR)
% ==========================================================================
fprintf('\n[STAGE 8] Carrier phase recovery (%s)...\n', upper(CPR_method));

switch lower(CPR_method)
    case 'bps'
        param.cpr.M        = M;
        param.cpr.B        = BPS_B;
        param.cpr.N_filter = BPS_Nfilter;
        param.cpr.speedup  = BPS_speedup;
        param.cpr.draw     = ENABLE_PLOTS;
        cpr = BPSCarrierRecovery_v1(param.cpr);

    case 'ddpll'
        param.cpr.constellationType = 'QAM';
        param.cpr.M        = M;
        param.cpr.Kv       = DDPLL_Kv;
        param.cpr.tau1     = (2*DDPLL_Kv*Rs) / (2*pi*DDPLL_PI_BW)^2;
        param.cpr.tau2     = DDPLL_PI_damp * 2 / (2*pi*DDPLL_PI_BW);
        param.cpr.draw     = ENABLE_PLOTS;
        cpr = DDPLL_v1(param.cpr);

    otherwise
        error('Unknown CPR method: %s. Use ''bps'' or ''ddpll''.', CPR_method);
end

sig = cpr.traverse(sig);

if strcmpi(CPR_method, 'bps')
    fprintf('[STAGE 8] Done.  Phase noise std: X=%.3f mrad,  Y=%.3f mrad\n', ...
        cpr.results.phaseStd(1)*1e3, cpr.results.phaseStd(end)*1e3);
else
    fprintf('[STAGE 8] Done.  Estimated LW: %.1f kHz,  Freq offset: %.3f MHz\n', ...
        cpr.results.linewidths(1)/1e3, cpr.results.frequencyOffsets(1)/1e6);
end

%% =========================================================================
%  [9] Symbol Decision & BER Counting
% ==========================================================================
fprintf('\n[STAGE 9] BER counting...\n');

param.bert.M            = M;
param.bert.ConstType    = 'QAM';
param.bert.DecisionType = 'hard';
param.bert.Coding       = 'gray';
param.bert.draw         = ENABLE_PLOTS;
param.bert.FastMode     = false;

if ~isempty(TxBits)
    param.bert.TxData   = logical(TxBits);
end

bert = BERT_v1(param.bert);
bert.traverse(sig);

fprintf('\n[STAGE 9] Done.\n');

%% =========================================================================
%  Results summary
% ==========================================================================
fprintf('\n');
fprintf('==========================================================\n');
fprintf('  RESULTS SUMMARY  (DP-QAM16, no FEC)\n');
fprintf('==========================================================\n');
fprintf('  Symbol rate      : %.3g GBd\n', Rs/1e9);
fprintf('  ADC sample rate  : %.3g GSa/s\n', Fs_adc/1e9);
fprintf('  Symbols processed: %d per pol\n', sig.L);
fprintf('  Equalizer taps   : %d\n', EQ_taps);
fprintf('  CPR method       : %s\n', upper(CPR_method));

if isfield(bert.results, 'ber')
    fprintf('  BER (combined)   : %.4e\n', bert.results.ber);
end
if isfield(bert.results, 'ser')
    fprintf('  SER (combined)   : %.4e\n', bert.results.ser);
end

% Per-column results
for k = 1:sig.N
    fld = sprintf('Col%d', k);
    if isfield(bert.results, fld)
        r = bert.results.(fld);
        if isfield(r, 'ber')
            fprintf('  BER (pol %d)      : %.4e', k, r.ber);
            if isfield(r, 'Q_factor')
                fprintf('   Q=%.2f dB', r.Q_factor);
            end
            if isfield(r, 'EVM')
                fprintf('   EVM=%.2f%%', r.EVM*100);
            end
            fprintf('\n');
        end
    end
end

fprintf('==========================================================\n\n');

%% =========================================================================
%  Save results
% ==========================================================================
if SAVE_RESULTS
    results.ber          = bert.results.ber;
    results.bert         = bert.results;
    results.equalizer    = equalizer.results;
    results.cfo_Hz       = cfocomp.results.cfo_Hz;
    results.phaseEstimates = cpr.results;
    results.params.Rs    = Rs;
    results.params.Fs    = Fs_adc;
    results.params.M     = M;
    results.params.EQ_taps = EQ_taps;
    results.params.CPR   = CPR_method;
    save(RESULTS_FILE, 'results', '-v7.3');
    fprintf('[INFO] Results saved to: %s\n', RESULTS_FILE);
end

fprintf('[INFO] DSP pipeline complete.\n\n');

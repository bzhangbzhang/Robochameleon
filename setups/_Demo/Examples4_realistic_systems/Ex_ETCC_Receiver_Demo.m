% ETCC Reference Receiver Demo - IEEE 802.3dj DP-16QAM
%
% Demonstrates the Extended Transmitter Constellation Closure (ETCC)
% reference receiver for IEEE 802.3dj coherent optical systems.
%
% The ETCC receiver evaluates the transmitter quality metric (ETCC / DeltaRSNR_Tx)
% using a standardized DSP chain:
%
%   [DC block] -> [IQ orth] -> [2x resample] -> [Ref LPF] -> [CD comp]
%       -> [2x2 MIMO FFE] -> [Decimate] -> [DDPLL] -> [ETCC metric]
%
% System configuration:
%   - Modulation:  DP-16QAM
%   - Symbol rate: 28 GBaud (demo; use 56.25 GBaud for 200GBASE-ER1/LR1)
%   - FEC target:  2e-2 pre-FEC BER (concatenated FEC w/ Hamming(128,120))
%
% References:
%   [1] fan_3dj_02a_2407 - IEEE P802.3dj Reference Receiver Design, July 2024
%   [2] maniloff_3dj_01a_2411 - ETCC Spec update, November 2024
%   [3] temprana_3dj_01a_2511 - ETCC receiver, November 2025

%% Initialize
robochameleon;
setpref('robochameleon', 'debugMode', 1);
clearall
close all

fprintf('=== ETCC Reference Receiver Demo (IEEE 802.3dj) ===\n\n');

%% ----------------------------------------------------------------
%  Transmitter configuration (DP-16QAM)
% ----------------------------------------------------------------
param.tx.M                = 16;           % 16-QAM
param.tx.symbolRate       = 28e9;         % 28 GBaud (use 56.25e9 for 200G/lane)
param.tx.N                = 2;            % Dual polarization
param.tx.modulationFormat = 'QAM';
param.tx.pulseShape       = 'rrc';        % Root-raised cosine
param.tx.rollOff          = 0.1;
param.tx.samplesPerSymbol = 8;            % 8 Sa/sym from AWG
param.tx.lengthSequence   = 2^15;         % sequence length [symbols]
param.tx.linewidth        = 100e3;        % Tx laser linewidth [Hz]

Transmitter = SimpleCoherentTransmitter_v1(param.tx);
TxField     = Transmitter.traverse();

fprintf('Transmitter: DP-16QAM @ %.1f GBaud  (%d symbols)\n', ...
    param.tx.symbolRate/1e9, param.tx.lengthSequence);

%% ----------------------------------------------------------------
%  Coherent receiver frontend
%  (optical hybrid + balanced PDs + ADC)
% ----------------------------------------------------------------
param.rx.linewidth          = 100e3;                    % LO linewidth [Hz]
param.rx.Fc                 = TxField.Fc + 100e6;       % 100 MHz frequency offset
param.rx.nModes             = 2;
param.rx.gaussianBandwidth  = 0.8 * param.tx.symbolRate; % ADC analog BW
param.rx.gaussianOrder      = 4;
param.rx.outputSamplingRate = 2 * param.tx.symbolRate;   % 2 Sa/sym at ADC output

CoherentRx = CoherentFrontend_v2(param.rx);
RxField     = CoherentRx.traverse(TxField);

fprintf('Coherent frontend: Fs = %.1f GSa/s (%.1f Sa/sym)\n\n', ...
    RxField.Fs/1e9, RxField.Nss);

%% ----------------------------------------------------------------
%  ETCC Reference Receiver DSP chain
%  Following IEEE P802.3dj specification
% ----------------------------------------------------------------

% Symbol rate (must match Tx)
Rs = param.tx.symbolRate;

% --- ETCC receiver parameters ---
param.etcc.Rs    = Rs;
param.etcc.Fs_in = RxField.Fs;   % input sampling rate
param.etcc.M     = param.tx.M;

% Reference LPF: Gaussian, BW = 0.75 * Rs (IEEE 802.3dj reference receiver BW)
param.etcc.lpf.type      = 'gaussian';
param.etcc.lpf.bandwidth = 0.75 * Rs;

% CD compensation: set L=0 for back-to-back
param.etcc.L      = 0;    % [km]  (set to fiber length for transmission)
param.etcc.D      = 17;   % [ps/nm/km]
param.etcc.lambda = 1550e-9;

% 2x2 MIMO T/2-spaced adaptive FFE
param.etcc.eq.taps           = 31;      % number of taps (IEEE 802.3dj uses 31)
param.etcc.eq.mu             = 1e-3;    % step size
param.etcc.eq.type           = 'mma';  % MMA for M-QAM (M>4)
param.etcc.eq.iter           = 4;      % training iterations
param.etcc.eq.cma_preconv    = 5000;   % CMA bootstrap symbols
param.etcc.eq.equalizer_conv = 20000;  % training symbols
param.etcc.eq.operation      = 'equalization';

% DDPLL carrier phase recovery
param.etcc.ddpll.Kv   = 0.3;
param.etcc.draw = false;  % suppress sub-unit plots (set true to debug)

% Build and run the ETCC receiver
ETCCRx       = ETCCReceiver_v1(param.etcc);
RxSymbols    = ETCCRx.traverse(RxField);

fprintf('ETCC receiver DSP chain complete.\n');
fprintf('  Input:  %.1f Sa/sym  ->  Output: %.1f Sa/sym\n\n', ...
    RxField.Nss, RxSymbols.Nss);

%% ----------------------------------------------------------------
%  ETCC Metric Calculation
% ----------------------------------------------------------------
param.etcc_metric.M          = param.tx.M;
param.etcc_metric.fec_ber_th = 2e-2;   % Concatenated FEC threshold (Hamming 128,120)
param.etcc_metric.draw       = true;

etccMetric = ETCCMetric_v1(param.etcc_metric);
etccMetric.traverse(RxSymbols);

fprintf('\n--- Summary ---\n');
fprintf('  ETCC (DeltaRSNR_Tx) = %.3f dB\n', etccMetric.results.etcc_db);
fprintf('  Pre-FEC BER         = %.2e\n',     etccMetric.results.pre_fec_ber);
fprintf('  Measured SNR        = %.2f dB\n',  etccMetric.results.rsnr_meas_db);
fprintf('  Reference SNR       = %.2f dB\n',  etccMetric.results.rsnr_ref_db);

%% ----------------------------------------------------------------
%  BER verification using BERT
% ----------------------------------------------------------------
% Get reference PRBS sequence from transmitter
PatternGen = findUnit(Transmitter, 'PatternGenerator_v1');
TxBits = PatternGenerator_v1.gen_prbs_v1(PatternGen.PRBSOrder, PatternGen.seed(1), ...
         2^PatternGen.PRBSOrder - 1);

param.BERT.M             = param.tx.M;
param.BERT.ConstType     = param.tx.modulationFormat;
param.BERT.TxData        = logical(TxBits);
param.BERT.DecisionType  = 'hard';
param.BERT.EnableMetrics = true;
param.BERT.draw          = true;

BERT = BERT_v1(param.BERT);
BERT.traverse(RxSymbols);

fprintf('\nBERT measured BER: %.2e\n', BERT.results.ber);

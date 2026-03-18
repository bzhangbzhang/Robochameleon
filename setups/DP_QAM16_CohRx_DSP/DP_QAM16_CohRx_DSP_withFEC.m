% DP_QAM16_CohRx_DSP_withFEC.m
%
% Comprehensive coherent DSP Rx pipeline for dual-polarization (DP) QAM16
% processing lab-captured ADC raw data WITH forward error correction (FEC).
%
% Extends DP_QAM16_CohRx_DSP_noFEC.m with a complete FEC layer:
%   - LDPC soft-decision decoding (SD-FEC)     [requires Comms Toolbox]
%   - Analytic threshold FEC model             [no toolbox required]
%   - Side-by-side pre-FEC vs post-FEC BER reporting
%   - Waterfall BER vs SNR sweep (optional)
%
% =========================================================================
%  Full DSP + FEC Pipeline
% =========================================================================
%
%  ADC raw data (XI, XQ, YI, YQ)
%       |
%  [1] LabADCDataLoader_v1         - Load raw I/Q, build signal_interface
%  [2] DCblock_v1                  - Remove DC offset
%  [3] QuadratureImbalanceCompensation_v1  - IQ orthogonalization
%  [4] Resample_v1                 - Resample to 2 Sa/sym
%  [5] CDCompensation_v1           - FFT-based CD compensation
%  [6] AdaptiveEqualizer_MMA_RDE_v1 - 2x2 MIMO butterfly (CMA->MMA)
%  [7] FrequencyOffsetCompensator_v1 - 4th-power CFO estimation
%  [8] BPSCarrierRecovery_v1       - Blind phase search CPR
%       |
%  [9] SoftDecisionFEC_v1          - LLR computation + LDPC decoding
%       |
%  Results: pre-FEC BER, post-FEC BER, SNR, EVM, GMI, Q-factor
%
% =========================================================================
%  Sweep Mode
% =========================================================================
%
%  Set RUN_SWEEP = true to generate a BER vs SNR waterfall curve.
%  Synthetic data is generated at each SNR point in SNR_SWEEP_DB.
%  This mode does not require real lab data.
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
fprintf('  DP-QAM16 Coherent DSP Rx  (with SD-FEC)\n');
fprintf('==========================================================\n\n');

%% =========================================================================
%  USER PARAMETERS
% ==========================================================================

% --- Data file -----------------------------------------------------------
DATAFILE        = fullfile(fileparts(mfilename('fullpath')), ...
                           'synthetic_adc_data.mat');
FORMAT          = 'mat';
VAR_NAMES       = {'ch1','ch2','ch3','ch4'};

% --- Signal parameters ---------------------------------------------------
Rs              = 32e9;
Fs_adc          = 80e9;
Fc              = 193.1e12;
M               = 16;
MAX_SAMPLES     = 2^18;

% --- CD compensation -----------------------------------------------------
CD_km           = 0;
D_ps_nm_km      = -17;
lambda_m        = 1550e-9;

% --- Equalizer -----------------------------------------------------------
EQ_taps         = 31;
EQ_mu           = 5e-4;
EQ_cma_preconv  = 5000;
EQ_conv_length  = 30000;
EQ_iter         = 3;
EQ_operation    = 'equalization';

% --- CFO recovery --------------------------------------------------------
CFO_search_GHz  = 3;
CFO_Nfft        = 2^20;

% --- Carrier phase recovery ----------------------------------------------
BPS_B           = 64;
BPS_Nfilter     = 40;
BPS_speedup     = false;
CPR_method      = 'bps';

% --- FEC -----------------------------------------------------------------
FEC_MODE        = 'ldpc';     % 'ldpc' | 'threshold' | 'turbo'
FEC_RATE        = 0.8;        % Net code rate (0.8 = 25% OH)
FEC_MAX_ITER    = 50;         % LDPC belief-propagation iterations

% --- Known Tx bits -------------------------------------------------------
TxBits          = [];

% --- Sweep mode ----------------------------------------------------------
RUN_SWEEP       = false;       % Set true for BER vs SNR waterfall
SNR_SWEEP_DB    = 12:2:28;    % SNR range for sweep [dB]

% --- Plotting & output ---------------------------------------------------
ENABLE_PLOTS    = true;
SAVE_RESULTS    = true;
RESULTS_FILE    = fullfile(fileparts(mfilename('fullpath')), 'results_withFEC.mat');

%% =========================================================================
%  Load synthetic metadata (if using generated test data)
% ==========================================================================
if ~RUN_SWEEP
    if exist(DATAFILE, 'file')
        tmp = load(DATAFILE, '-mat');
        if isfield(tmp, 'metadata')
            meta  = tmp.metadata;
            Rs    = meta.Rs;
            Fs_adc = meta.Fs;
            Fc    = meta.Fc;
            if isfield(meta, 'bits_X') && isempty(TxBits)
                TxBits = [meta.bits_X(:); meta.bits_Y(:)];
                fprintf('[INFO] Loaded %d known Tx bits.\n', length(TxBits));
            end
        end
    else
        error('Data file not found: %s\nRun generate_synthetic_ADC_data.m first.', DATAFILE);
    end
end

%% =========================================================================
%  Main processing function (called once per SNR point in sweep mode)
% ==========================================================================
if RUN_SWEEP
    % -----------------------------------------------------------------------
    %  SNR sweep: generate synthetic data at each SNR, run DSP + FEC
    % -----------------------------------------------------------------------
    fprintf('\n[SWEEP] Running BER vs SNR waterfall...\n');
    n_pts        = length(SNR_SWEEP_DB);
    ber_preFEC   = zeros(1, n_pts);
    ber_postFEC  = zeros(1, n_pts);
    gmi_vals     = zeros(1, n_pts);
    evm_vals     = zeros(1, n_pts);

    for si = 1:n_pts
        snr_pt = SNR_SWEEP_DB(si);
        fprintf('\n--- SNR = %.1f dB ---\n', snr_pt);

        % Generate data at this SNR
        generate_synthetic_ADC_data(snr_pt);

        % Run DSP pipeline and FEC
        [bpre, bpost, gmi, evm] = runPipeline(DATAFILE, FORMAT, VAR_NAMES, ...
            Rs, Fs_adc, Fc, M, MAX_SAMPLES, ...
            CD_km, D_ps_nm_km, lambda_m, ...
            EQ_taps, EQ_mu, EQ_cma_preconv, EQ_conv_length, EQ_iter, EQ_operation, ...
            CFO_search_GHz, CFO_Nfft, ...
            CPR_method, BPS_B, BPS_Nfilter, BPS_speedup, ...
            FEC_MODE, FEC_RATE, FEC_MAX_ITER, ...
            [], false);

        ber_preFEC(si)  = bpre;
        ber_postFEC(si) = bpost;
        gmi_vals(si)    = gmi;
        evm_vals(si)    = evm;

        fprintf('  Pre-FEC BER: %.4e,  Post-FEC BER: %.4e\n', bpre, bpost);
    end

    % Plot waterfall
    if ENABLE_PLOTS
        figure('Name', 'BER Waterfall - DP-QAM16 SD-FEC', 'Position', [100 100 900 500]);
        subplot(1,2,1);
        semilogy(SNR_SWEEP_DB, ber_preFEC, 'b-o', 'LineWidth', 2, 'DisplayName', 'Pre-FEC');
        hold on;
        semilogy(SNR_SWEEP_DB, max(ber_postFEC, 1e-18), 'r-s', 'LineWidth', 2, ...
            'DisplayName', sprintf('Post-FEC (%s, rate=%.2f)', upper(FEC_MODE), FEC_RATE));
        yline(3.8e-3, 'k--', 'HD-FEC limit', 'LineWidth', 1.5);
        yline(2e-2,   'g--', 'SD-FEC limit', 'LineWidth', 1.5);
        grid on;  legend('Location','southwest');
        xlabel('SNR [dB]');  ylabel('BER');
        title(sprintf('DP-QAM16 BER Waterfall  (OH=%.1f%%)', (1/FEC_RATE-1)*100));
        ylim([1e-18, 0.6]);

        subplot(1,2,2);
        plot(SNR_SWEEP_DB, gmi_vals, 'b-o', 'LineWidth', 2);
        yline(FEC_RATE * log2(M), 'r--', sprintf('Code rate \\cdot m = %.2f', FEC_RATE*log2(M)), ...
            'LineWidth', 1.5);
        grid on;
        xlabel('SNR [dB]');  ylabel('GMI [b/sym]');
        title('Generalized Mutual Information');
    end

    % Print sweep table
    fprintf('\n  SNR[dB] | Pre-FEC BER  | Post-FEC BER | GMI [b/sym]\n');
    fprintf('  --------|--------------|--------------|------------\n');
    for si = 1:n_pts
        fprintf('  %6.1f  | %12.4e | %12.4e | %11.4f\n', ...
            SNR_SWEEP_DB(si), ber_preFEC(si), ber_postFEC(si), gmi_vals(si));
    end

    sweep_results.SNR_dB     = SNR_SWEEP_DB;
    sweep_results.preFEC_ber = ber_preFEC;
    sweep_results.postFEC_ber = ber_postFEC;
    sweep_results.GMI        = gmi_vals;
    sweep_results.EVM        = evm_vals;

    if SAVE_RESULTS
        save(RESULTS_FILE, 'sweep_results', '-v7.3');
        fprintf('\n[INFO] Sweep results saved to: %s\n', RESULTS_FILE);
    end

else
    % -----------------------------------------------------------------------
    %  Single-shot mode: run DSP + FEC on the loaded data file
    % -----------------------------------------------------------------------
    [bpre, bpost, gmi, evm, full_results] = runPipeline(DATAFILE, FORMAT, VAR_NAMES, ...
        Rs, Fs_adc, Fc, M, MAX_SAMPLES, ...
        CD_km, D_ps_nm_km, lambda_m, ...
        EQ_taps, EQ_mu, EQ_cma_preconv, EQ_conv_length, EQ_iter, EQ_operation, ...
        CFO_search_GHz, CFO_Nfft, ...
        CPR_method, BPS_B, BPS_Nfilter, BPS_speedup, ...
        FEC_MODE, FEC_RATE, FEC_MAX_ITER, ...
        TxBits, ENABLE_PLOTS);

    fprintf('\n');
    fprintf('==========================================================\n');
    fprintf('  RESULTS SUMMARY  (DP-QAM16, %s FEC, OH=%.1f%%)\n', ...
        upper(FEC_MODE), (1/FEC_RATE-1)*100);
    fprintf('==========================================================\n');
    fprintf('  Pre-FEC  BER  : %.4e\n', bpre);
    fprintf('  Post-FEC BER  : %.4e\n', bpost);
    fprintf('  EVM (rms)     : %.2f%%\n', evm*100);
    fprintf('  SNR (est)     : %.2f dB\n', full_results.SNR_dB);
    fprintf('  GMI           : %.4f b/sym\n', gmi);
    fprintf('  Coding gain   : %.2f dB (pre->post)\n', ...
        20*log10(erfcinv(2*bpre)/erfcinv(2*max(bpost,1e-20))));
    fprintf('==========================================================\n\n');

    if SAVE_RESULTS
        save(RESULTS_FILE, 'full_results', '-v7.3');
        fprintf('[INFO] Results saved to: %s\n', RESULTS_FILE);
    end
end

%% =========================================================================
%  Pipeline function (encapsulated for sweep re-use)
% ==========================================================================
function [bpre, bpost, gmi, evm, res] = runPipeline( ...
        datafile, fmt, varnames, Rs, Fs_adc, Fc, M, max_samp, ...
        CD_km, D_ps_nm_km, lambda_m, ...
        eq_taps, eq_mu, eq_cma, eq_conv, eq_iter, eq_op, ...
        cfo_srch, cfo_nfft, ...
        cpr_method, bps_B, bps_Nf, bps_sp, ...
        fec_mode, fec_rate, fec_iter, ...
        TxBits, do_plot)

    % --- [1] Load -------------------------------------------------------
    p.filename   = datafile;
    p.format     = fmt;
    p.varNames   = varnames;
    p.Fs         = Fs_adc;
    p.Rs         = Rs;
    p.Fc         = Fc;
    p.normalize  = false;
    p.maxSamples = max_samp;
    sig = LabADCDataLoader_v1(p).traverse();

    % --- [2] DC block ---------------------------------------------------
    sig = DCblock_v1(struct('mode','polarization')).traverse(sig);
    E   = sig.E;
    for k = 1:sig.N
        E(:,k) = E(:,k) / rms(abs(E(:,k)));
    end
    sig = sig.set('E', E);

    % --- [3] IQ imbalance -----------------------------------------------
    sig = QuadratureImbalanceCompensation_v1().traverse(sig);

    % --- [4] Resample to 2 Sa/sym ---------------------------------------
    sig = Resample_v1(struct('newFs', 2*Rs, 'method', 'spline')).traverse(sig);

    % --- [5] CD compensation --------------------------------------------
    sig = CDCompensation_v1(struct('D', D_ps_nm_km, 'L', CD_km, ...
                                    'lambda', lambda_m)).traverse(sig);

    % --- [6] Adaptive equalizer -----------------------------------------
    eq_param.taps           = eq_taps;
    eq_param.mu             = eq_mu;
    eq_param.type           = 'mma';
    eq_param.h_ortho        = true;
    eq_param.cma_preconv    = eq_cma;
    eq_param.equalizer_conv = eq_conv;
    eq_param.iter           = eq_iter;
    eq_param.constellation  = constref('QAM', M);
    eq_param.operation      = eq_op;
    eq_param.draw           = false;   % suppress during sweep
    equalizer = AdaptiveEqualizer_MMA_RDE_v1(eq_param);
    sig       = equalizer.traverse(sig);

    % --- [7] CFO compensation -------------------------------------------
    cfo_param.search_range = cfo_srch * 1e9;
    cfo_param.Nfft         = cfo_nfft;
    cfo_param.compensate   = true;
    cfo_param.draw         = false;
    cfocomp = FrequencyOffsetCompensator_v1(cfo_param);
    sig     = cfocomp.traverse(sig);

    % --- [8] Carrier phase recovery -------------------------------------
    switch lower(cpr_method)
        case 'bps'
            cpr_p.M        = M;
            cpr_p.B        = bps_B;
            cpr_p.N_filter = bps_Nf;
            cpr_p.speedup  = bps_sp;
            cpr_p.draw     = false;
            cpr = BPSCarrierRecovery_v1(cpr_p);
        case 'ddpll'
            cpr_p.constellationType = 'QAM';
            cpr_p.M   = M;
            cpr_p.Kv  = 0.3;
            cpr_p.tau1 = (2*0.3*Rs)/(2*pi*100e6)^2;
            cpr_p.tau2 = 5*2/(2*pi*100e6);
            cpr_p.draw = false;
            cpr = DDPLL_v1(cpr_p);
    end
    sig = cpr.traverse(sig);

    % --- [9] FEC (SD-FEC) -----------------------------------------------
    fec_p.mode      = fec_mode;
    fec_p.M         = M;
    fec_p.rate      = fec_rate;
    fec_p.max_iter  = fec_iter;
    fec_p.TxBits    = TxBits;
    fec_p.draw      = do_plot;
    fec = SoftDecisionFEC_v1(fec_p);
    fec.traverse(sig);

    % --- Extract results ------------------------------------------------
    bpre   = fec.results.preFEC_ber;
    bpost  = fec.results.postFEC_ber;
    gmi    = fec.results.GMI;
    evm    = fec.results.EVM_rms;

    res             = fec.results;
    res.cfo_Hz      = cfocomp.results.cfo_Hz;
    res.equalizer   = equalizer.results;
end

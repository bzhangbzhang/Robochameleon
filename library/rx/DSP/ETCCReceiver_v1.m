%> @file ETCCReceiver_v1.m
%> @brief ETCC reference receiver for IEEE 802.3dj DP-16QAM (200 Gbps/lane)
%>
%> @class ETCCReceiver_v1
%> @brief ETCC reference receiver DSP module (IEEE 802.3dj)
%>
%> @ingroup coreDSP
%>
%> Implements the standardized ETCC (Extended Transmitter Constellation Closure)
%> reference receiver DSP chain for IEEE 802.3dj DP-16QAM coherent optical
%> systems operating at 200 Gbps per lane (56.25 GBaud).
%>
%> This module is used to evaluate the Extended Transmitter Constellation
%> Closure (ETCC) metric, which characterizes the transmitter's contribution
%> to the Required Signal-to-Noise Ratio (RSNR) penalty.
%>
%> __Block Diagram__
%>
%>  Input (2-pol complex, >= 2 Sa/sym)
%>       |
%>       v
%>  [1] DCblock_v1          -- Remove DC offset (I and Q independently)
%>       |
%>       v
%>  [2] QuadratureImbalanceCompensation_v1  -- Gram-Schmidt IQ orthogonalization
%>       |
%>       v
%>  [3] Resample_v1         -- Resample to exactly 2 Sa/sym (T/2-spaced)
%>       |
%>       v
%>  [4] BaseBandFilter_v1   -- Reference LPF (Gaussian, BW = 0.75*Rs)
%>                             Emulates reference receiver frontend bandwidth
%>       |
%>       v
%>  [5] CDCompensation_v1   -- Frequency-domain CD compensation
%>                             (skip by setting param.L = 0 for B2B)
%>       |
%>       v
%>  [6] AdaptiveEqualizer_MMA_RDE_v1  -- 2x2 MIMO T/2-spaced adaptive FFE
%>                                       (31 taps, MMA for 16-QAM)
%>       |
%>       v
%>  [7] Decimate_v1         -- Downsample to 1 Sa/sym
%>       |
%>       v
%>  [8] DDPLL_v1            -- Carrier phase recovery (type-II DD-PLL)
%>       |
%>       v
%>  Output (2-pol complex, 1 Sa/sym) --> ETCCMetric_v1
%>
%>
%> __Parameters__
%>
%> The constructor accepts a single struct with fields described below.
%> Fields are grouped by subsystem.  All have sensible defaults for
%> 200GBASE-ER1/LR1 at 56.25 GBaud.
%>
%> __Example - back-to-back 16-QAM__
%> @code
%> param.Rs          = 56.25e9;    % 56.25 GBaud
%> param.Fs_in       = 112.5e9;   % input sampling rate (2 Sa/sym)
%> param.M           = 16;         % 16-QAM
%>
%> % CD compensation (set L=0 for back-to-back)
%> param.L           = 0;          % fiber length [km]
%>
%> % Equalizer
%> param.eq.taps     = 31;
%> param.eq.mu       = 1e-3;
%>
%> % Carrier recovery
%> param.ddpll.Kv    = 0.3;
%>
%> rx = ETCCReceiver_v1(param);
%> rxSymbols = rx.traverse(rxSignal);
%> @endcode
%>
%> __References__
%>
%> [1] IEEE P802.3dj, "Reference receiver design for transmitter constellation
%>     closure", fan_3dj_02a_2407, July 2024.
%> [2] IEEE P802.3dj, "Updates on ETCC specification for 802.3dj",
%>     maniloff_3dj_01a_2411, November 2024.
%> [3] Temprana et al., "ETCC receiver", temprana_3dj_01a_2511, November 2025.
%>
%> @see DCblock_v1
%> @see QuadratureImbalanceCompensation_v1
%> @see Resample_v1
%> @see BaseBandFilter_v1
%> @see CDCompensation_v1
%> @see AdaptiveEqualizer_MMA_RDE_v1
%> @see Decimate_v1
%> @see DDPLL_v1
%> @see ETCCMetric_v1
%>
%> @author Robochameleon
%> @version 1
classdef ETCCReceiver_v1 < module

    properties
        %> Number of inputs (one dual-pol complex baseband signal)
        nInputs  = 1;
        %> Number of outputs (equalized symbols, 1 Sa/sym, 2 pol)
        nOutputs = 1;
    end

    methods

        %> @brief Class constructor
        %>
        %> Builds the ETCC reference receiver DSP chain for IEEE 802.3dj.
        %>
        %> __Required parameters__
        %> @param param.Rs          Symbol rate [Hz] (default: 56.25e9 for 200G/lane)
        %> @param param.Fs_in       Input sampling rate [Hz] (default: 2*Rs)
        %>
        %> __Modulation__
        %> @param param.M           Modulation order (default: 16, i.e. 16-QAM)
        %>
        %> __Reference LPF (step 4)__
        %> @param param.lpf.type       Filter type: 'gaussian'|'ideal' (default: 'gaussian')
        %> @param param.lpf.bandwidth  3-dB bandwidth [Hz] (default: 0.75*Rs)
        %>
        %> __CD Compensation (step 5)__
        %> @param param.L           Fiber length [km] (default: 0, B2B)
        %> @param param.D           Dispersion [ps/nm/km] (default: 17)
        %> @param param.lambda      Carrier wavelength [m] (default: 1550e-9)
        %>
        %> __2x2 MIMO FFE (step 6)__
        %> @param param.eq.taps        Number of equalizer taps (default: 31)
        %> @param param.eq.mu          Tap update step size (default: 1e-3)
        %> @param param.eq.type        Algorithm: 'mma'|'cma' (default: 'mma')
        %> @param param.eq.iter        Training iterations (default: 4)
        %> @param param.eq.cma_preconv CMA pre-convergence symbols (default: 5000)
        %> @param param.eq.equalizer_conv Training length symbols (default: 20000)
        %> @param param.eq.operation   Mode: 'equalization' (default)
        %>
        %> __Carrier Phase Recovery (step 8)__
        %> @param param.ddpll.Kv         Loop gain (default: 0.3)
        %> @param param.ddpll.tau1       PI time constant 1 (default: auto)
        %> @param param.ddpll.tau2       PI time constant 2 (default: auto)
        %> @param param.ddpll.constellationType  (default: 'QAM')
        %>
        %> @retval obj  ETCCReceiver_v1 module
        function obj = ETCCReceiver_v1(param)
            if nargin < 1, param = struct(); end

            %% ---- Default parameters --------------------------------
            Rs   = paramdefault(param, 'Rs',   56.25e9);   % 56.25 GBaud
            Fs_in = paramdefault(param, 'Fs_in', 2*Rs);    % 2 Sa/sym input
            M    = paramdefault(param, 'M',    16);         % 16-QAM

            % LPF defaults (reference receiver BW = 0.75*Rs per IEEE 802.3dj)
            if ~isfield(param, 'lpf'), param.lpf = struct(); end
            lpf_type = paramdefault(param.lpf, 'type',      'gaussian');
            lpf_bw   = paramdefault(param.lpf, 'bandwidth',  0.75*Rs);

            % CD compensation defaults
            cd_L      = paramdefault(param, 'L',      0);         % km
            cd_D      = paramdefault(param, 'D',      17);        % ps/nm/km
            cd_lambda = paramdefault(param, 'lambda', 1550e-9);   % m

            % 2x2 MIMO equalizer defaults
            if ~isfield(param, 'eq'), param.eq = struct(); end
            eq_taps        = paramdefault(param.eq, 'taps',          31);
            eq_mu          = paramdefault(param.eq, 'mu',            1e-3);
            eq_type        = paramdefault(param.eq, 'type',          'mma');
            eq_iter        = paramdefault(param.eq, 'iter',           4);
            eq_cma_preconv = paramdefault(param.eq, 'cma_preconv',   5000);
            eq_conv        = paramdefault(param.eq, 'equalizer_conv', 20000);
            eq_operation   = paramdefault(param.eq, 'operation',     'equalization');

            % DDPLL defaults
            if ~isfield(param, 'ddpll'), param.ddpll = struct(); end
            ddpll_Kv   = paramdefault(param.ddpll, 'Kv',  0.3);
            % Standard PI loop for ~100 MHz bandwidth, damping = 5
            PI_BW      = 100e6;
            PI_damp    = 5;
            ddpll_tau1 = paramdefault(param.ddpll, 'tau1', ...
                         (2*ddpll_Kv*Rs) / (2*pi*PI_BW)^2);
            ddpll_tau2 = paramdefault(param.ddpll, 'tau2', ...
                         PI_damp * 2 / (2*pi*PI_BW));

            %% ---- Build sub-unit parameter structs ------------------

            % [1] DC block
            p_dc.mode = 'channel';

            % [2] IQ orthogonalization: no params needed (constructor takes none)

            % [3] Resampler to 2 Sa/sym
            p_resamp.newFs = 2 * Rs;
            p_resamp.method = 'spline';

            % [4] Reference LPF
            p_lpf.type      = lpf_type;
            p_lpf.bandwidth = lpf_bw;

            % [5] CD compensation
            p_cd.L      = cd_L;
            p_cd.D      = -cd_D;   % negative to compensate
            p_cd.lambda = cd_lambda;

            % [6] 2x2 MIMO FFE
            p_eq.taps          = eq_taps;
            p_eq.mu            = eq_mu;
            p_eq.type          = eq_type;
            p_eq.iter          = eq_iter;
            p_eq.cma_preconv   = eq_cma_preconv;
            p_eq.equalizer_conv = eq_conv;
            p_eq.operation     = eq_operation;
            p_eq.h_ortho       = true;
            p_eq.constellation = constref('QAM', M);
            p_eq.draw          = paramdefault(param, 'draw', false);

            % [7] Decimator (2 Sa/sym -> 1 Sa/sym) - no params

            % [8] DDPLL carrier phase recovery
            p_ddpll.Kv                 = ddpll_Kv;
            p_ddpll.tau1               = ddpll_tau1;
            p_ddpll.tau2               = ddpll_tau2;
            p_ddpll.constellationType  = 'QAM';
            p_ddpll.draw               = paramdefault(param, 'draw', false);

            %% ---- Instantiate units ---------------------------------
            dc      = DCblock_v1(p_dc);
            iqcomp  = QuadratureImbalanceCompensation_v1();
            resamp  = Resample_v1(p_resamp);
            lpf     = BaseBandFilter_v1(p_lpf);
            cdc     = CDCompensation_v1(p_cd);
            eq      = AdaptiveEqualizer_MMA_RDE_v1(p_eq);
            decim   = Decimate_v1({});
            ddpll   = DDPLL_v1(p_ddpll);

            %% ---- Wire the DSP chain --------------------------------
            % Module input -> DC block
            obj.connectInputs({dc}, 1);

            % DC block -> IQ orthogonalization
            dc.connectOutputs(iqcomp, 1);

            % IQ orth -> Resampler (2 Sa/sym)
            iqcomp.connectOutputs(resamp, 1);

            % Resampler -> Reference LPF
            resamp.connectOutputs(lpf, 1);

            % LPF -> CD compensation
            lpf.connectOutputs(cdc, 1);

            % CD comp -> 2x2 MIMO FFE
            cdc.connectOutputs(eq, 1);

            % FFE -> Decimator (1 Sa/sym)
            eq.connectOutputs(decim, 1);

            % Decimator -> DDPLL carrier recovery
            decim.connectOutputs(ddpll, 1);

            % DDPLL -> module output
            ddpll.connectOutputs(obj.outputBuffer, 1);

            %% ---- Finalize module ----------------------------------
            exportModule(obj);
        end

    end % methods

end

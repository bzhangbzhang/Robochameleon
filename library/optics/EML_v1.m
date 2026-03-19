%> @file EML_v1.m
%> @brief Electro-absorption Modulated Laser model for scale-out optical interconnects
%>
%> @class EML_v1
%> @brief Electro-absorption Modulated Laser (EML) model
%>
%> @ingroup physModels
%>
%> Models an EML operating at 1310nm, consistent with Lumentum's differential
%> EML platform demonstrated at OFC 2026 for 1.6T DR4 applications
%> (4×400G per module).  An EML integrates a DFB laser section that provides
%> a stable CW optical carrier with a monolithically integrated electro-
%> absorption (EA) modulator section that imposes high-speed intensity
%> modulation with negative frequency chirp.
%>
%> __Physical model__
%>
%> 1. **DFB laser** — CW source with Lorentzian phase noise at linewidth
%>    specified by param.linewidth (default 100 kHz, matching the Lumentum
%>    UHP laser spec of <100 kHz).  High output power (default +14 dBm)
%>    matches the >1 W (30 dBm) super-high-power laser product, coupled down
%>    to the EA section output.
%>
%> 2. **EA transfer function** — The normalized power transmission as a
%>    function of applied voltage is modeled by a phenomenological curve:
%>
%>       T(V) = (1 - r_ER) * exp(-(V - V_bias)^2 / (2*V_sigma^2)) + r_ER
%>
%>    where r_ER = 10^(-extinctionRatio/10) is the minimum transmission
%>    (on/off floor), V_bias is the DC bias, and V_sigma is derived from the
%>    drive swing and extinction ratio.  This Gaussian roll-off approximates
%>    the Franz-Keldysh electroabsorption characteristic measured in typical
%>    1310nm bulk EA devices.
%>
%> 3. **Frequency chirp** — The EA section exhibits a *negative* linewidth
%>    enhancement factor alpha_EA (default -0.7), giving negative (blue-red)
%>    chirp that improves chromatic dispersion tolerance on SMF links:
%>
%>       delta_f = alpha_EA / (4*pi) * d/dt[ln(T)]
%>
%> 4. **Insertion loss** — EA section excess insertion loss added to the
%>    extinction-ratio-related loss.
%>
%> 5. **Temperature derating** — Power and linewidth degrade with junction
%>    temperature.
%>
%> __Operating modes__
%>
%> * **Source mode** (nInputs = 0): Fs and Lnoise required.  Returns a
%>   CW field with DFB phase noise — suitable as an LO or for back-to-back.
%>
%> * **Modulated mode** (nInputs = 1): Accepts a real electrical drive
%>   signal_interface (voltage waveform).  Returns an intensity-modulated
%>   optical field with chirp and phase noise.
%>
%> __Example (400G NRZ/PAM4 lane)__
%> @code
%>   % 26.5 Gbaud, one lane of a 1.6T DR4 module
%>   Fs = 106e9;  Rs = 26.5e9;  L = 2^16;
%>   t  = (0:L-1).'/Fs;
%>   % PAM4 drive voltage: 4 levels in [-2, 2] V around Vbias = -1.5 V
%>   Vpam = [-1.5, -0.5, 0.5, 1.5];
%>   sym  = Vpam(randi(4, L, 1)).';
%>   driveSig = signal_interface(sym(:), struct('Fs', Fs, 'Rs', Rs, ...
%>                  'Fc', 0, 'P', pwr(30, {3, 'dBm'})));
%>
%>   param.eml.Power = pwr(150, {14, 'dBm'});
%>
%>   eml    = EML_v1(param.eml);
%>   optSig = eml.traverse(driveSig);
%> @endcode
%>
%> __References__
%>
%> * \anchor Lumentum2026EML [1] Lumentum, "OFC 2026: 1.6T DR4 OSFP with
%>   4×400G differential EMLs at 1310nm," March 2026.
%>
%> * \anchor Kaminow [2] I. P. Kaminow et al. (Eds.), "Optical Fiber
%>   Telecommunications VIA," Academic Press, 2013, Ch. 2.
%>
%> * \anchor Devaux [3] F. Devaux et al., "Simple measurement of fiber
%>   dispersion and chirp parameter of intensity modulated light emitter,"
%>   J. Lightw. Technol., vol. 11, pp. 1937-1940, 1993.
%>
%> @author Robochameleon contributor
%>
%> @see VCSEL_v1, Laser_v1, OCS_v1
%>
%> @version 1
classdef EML_v1 < unit

    properties
        %> Number of inputs (0: CW source, 1: modulated mode)
        nInputs;
        %> Number of outputs
        nOutputs = 1;

        %> Carrier frequency [Hz]. Default: 1310 nm
        Fc = const.c/1310e-9;
        %> DFB output power into EA section [pwr object]. Default: +14 dBm
        Power = pwr(inf, 14);

        %> Sampling frequency [Hz] — required in source mode
        Fs;
        %> Symbol rate [Hz]
        Rs = 1;
        %> Signal length [samples] — required in source mode
        Lnoise;

        % --- DFB laser section ---
        %> DFB Lorentzian linewidth [Hz]. Default: 100e3 (<100 kHz per Lumentum UHP spec)
        linewidth = 100e3;

        % --- EA modulator section ---
        %> EA linewidth enhancement factor (negative = negative chirp) [unitless]
        alpha_EA = -0.7;
        %> Extinction ratio (on/off ratio) [dB]. Default: 12 dB
        extinctionRatio = 12;
        %> EA modulator DC bias voltage [V]. Default: -1.5 V
        V_bias = -1.5;
        %> EA drive voltage swing (peak-to-peak around bias) [V]. Default: 2.0 V
        V_swing = 2.0;
        %> EA modulator excess insertion loss [dB]. Default: 4 dB
        insertionLoss = 4;

        % --- Temperature derating ---
        %> Junction operating temperature [deg C]
        operatingTemp = 25;
        %> Reference temperature for nominal parameters [deg C]
        refTemp = 25;
        %> Power derating coefficient [dB/deg C]. Default: 0.05 dB/°C
        tempCoeff_Power = 0.05;
        %> Linewidth derating [Hz/deg C]. Default: 5e3 Hz/°C (broader at higher T)
        tempCoeff_lw = 5e3;
        %> Maximum rated junction temperature [deg C]
        maxTemp = 80;

        %> Internal phase noise model (PhaseNoiseModel_v1)
        model;
    end

    methods

        %> @brief Class constructor
        %>
        %> @param param.Fc              Carrier frequency [Hz]. [Default: const.c/1310e-9]
        %> @param param.Power           DFB output power [pwr]. [Default: pwr(inf,14)]
        %> @param param.Fs              Sampling frequency [Hz]. Required in source mode.
        %> @param param.Rs              Symbol rate [Hz]. [Default: 1]
        %> @param param.Lnoise          Signal length [samples]. Required in source mode.
        %> @param param.linewidth        DFB linewidth [Hz]. [Default: 100e3]
        %> @param param.alpha_EA        EA chirp factor [unitless]. [Default: -0.7]
        %> @param param.extinctionRatio  On/off ratio [dB]. [Default: 12]
        %> @param param.V_bias          EA bias voltage [V]. [Default: -1.5]
        %> @param param.V_swing         EA drive voltage swing [V]. [Default: 2.0]
        %> @param param.insertionLoss   Excess EA insertion loss [dB]. [Default: 4]
        %> @param param.operatingTemp   Junction temperature [deg C]. [Default: 25]
        %> @param param.maxTemp         Maximum temperature [deg C]. [Default: 80]
        %>
        %> @retval obj  An instance of EML_v1
        function obj = EML_v1(param)
            REQUIRED_PARAMS = {};
            QUIET_PARAMS = {'Fs', 'Lnoise', 'model', 'nInputs', 'nOutputs', ...
                'draw', 'Power', 'results', 'label'};

            if isfield(param, 'Fs') && isfield(param, 'Lnoise')
                obj.Fs     = param.Fs;
                obj.Lnoise = param.Lnoise;
                obj.nInputs = 0;
            else
                robolog(['EML_v1: Fs/Lnoise not specified — operating in modulated ' ...
                    'mode; parameters taken from drive signal.'], 'NFO0');
                obj.nInputs = 1;
            end

            param.Power = paramdefault(param, 'Power', pwr(inf, 14));
            obj.setparams(param, REQUIRED_PARAMS, QUIET_PARAMS);

            if obj.operatingTemp > obj.maxTemp
                robolog(sprintf(['EML junction temperature (%.0f°C) exceeds rated ' ...
                    'maximum (%.0f°C).'], obj.operatingTemp, obj.maxTemp), 'WRN');
            end

            % Initialise DFB phase noise model (Lorentzian)
            param_model.type      = 'linear';
            param_model.linewidth = obj.linewidth;
            param_model.Lpsd      = 1;      % Lorentzian: no 1/f tail
            obj.model = PhaseNoiseModel_v1(param_model);
            obj.draw  = paramdefault(param, 'draw', 0);
        end

        %> @brief Traverse function
        %>
        %> @param varargin  (optional) Electrical drive signal_interface [voltage waveform]
        %>
        %> @retval out  Optical signal_interface at obj.Fc (1310nm by default)
        function out = traverse(obj, varargin)
            if obj.nInputs == 1 && isempty(varargin)
                robolog('EML_v1 is in modulated mode but received no drive signal.', 'ERR');
            end
            if obj.nInputs == 0 && ~isempty(varargin)
                robolog('EML_v1 is in CW mode but received an unexpected input.', 'ERR');
            end

            if obj.nInputs == 1
                drive = varargin{1};
                if drive.N > 1 || ~isreal(drive.get)
                    robolog('Drive signal must be real-valued and single-column.', 'ERR');
                end
                obj.Fs     = drive.Fs;
                obj.Rs     = drive.Rs;
                obj.Lnoise = drive.L;
            end

            % Temperature derating
            deltaT = obj.operatingTemp - obj.refTemp;
            Power_derated = obj.Power - obj.tempCoeff_Power * deltaT;
            lw_derated    = obj.linewidth + obj.tempCoeff_lw * max(deltaT, 0);

            % Generate DFB phase noise (Lorentzian)
            obj.model.linewidth = lw_derated;
            obj.model.MinFreq   = obj.Fs / obj.model.Lpsd;
            obj.model.MaxFreq   = obj.Fs / 2;
            [FMnoiseCal, ~]     = obj.model.genPSD();
            pn = obj.genPhaseNoise(FMnoiseCal);
            pn = pn(1:obj.Lnoise);

            P_dfb = Power_derated.Ptot('W') * 10^(-obj.insertionLoss/10);

            if obj.nInputs == 0
                % CW mode
                field = sqrt(P_dfb) .* exp(1j .* pn);
                P_out = pwr(Power_derated.SNR, {10*log10(P_dfb*1e3 + eps), 'dBm'});

            else
                driveV = drive.get();
                driveV = driveV(:);

                % EA transfer function T(V):
                % Gaussian model calibrated to extinction ratio and drive swing
                r_ER    = 10^(-obj.extinctionRatio/10);   % min transmission
                V_sigma = obj.V_swing / (2 * sqrt(-2*log(r_ER + eps)));
                V_sigma = max(V_sigma, 0.1);               % guard

                T_ea = (1 - r_ER) .* exp(-(driveV - obj.V_bias).^2 ./ ...
                                          (2 * V_sigma^2)) + r_ER;
                T_ea = min(max(T_ea, r_ER), 1);

                % Instantaneous power
                P_inst = P_dfb .* T_ea;

                % Negative chirp from EA
                logP      = log(max(P_inst, eps));
                dlogP_dt  = gradient(logP) .* obj.Fs;
                df_chirp  = (obj.alpha_EA / (4*pi)) .* dlogP_dt;
                phi_chirp = cumsum(2*pi .* df_chirp ./ obj.Fs);

                field = sqrt(P_inst) .* exp(1j .* (pn + phi_chirp));

                P_mean_W   = mean(P_inst);
                P_mean_dBm = 10*log10(P_mean_W * 1e3 + eps);
                P_out = pwr(Power_derated.SNR, {P_mean_dBm, 'dBm'});
            end

            % Record results
            obj.results.Power_derated_dBm = Power_derated.Ptot('dBm');
            obj.results.lw_derated_Hz     = lw_derated;
            obj.results.P_dfb_dBm         = 10*log10(P_dfb*1e3 + eps);

            out = signal_interface(field(:), ...
                struct('Fs', obj.Fs, 'Rs', obj.Rs, 'P', P_out, 'Fc', obj.Fc));
        end

    end

    methods (Access = private)

        %> @brief Generate Lorentzian phase noise
        function pn = genPhaseNoise(obj, FMnoiseCal)
            Lgen  = obj.Lnoise;
            H_FN  = FMnoiseCal(:);
            % Lorentzian: single-sample filter
            h_fn  = obj.Fs * sqrt(H_FN / 2);
            noise = awgn(zeros(Lgen, 1), 0) / sqrt(obj.Fs);
            fn    = h_fn .* noise;
            pn    = cumsum(2*pi .* fn ./ obj.Fs);
        end

    end

end

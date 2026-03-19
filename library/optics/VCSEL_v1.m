%> @file VCSEL_v1.m
%> @brief Directly modulated 1060nm VCSEL model for optical scale-up interconnects
%>
%> @class VCSEL_v1
%> @brief Directly modulated 1060nm VCSEL model for optical scale-up interconnects
%>
%> @ingroup physModels
%>
%> Models a directly modulated Vertical-Cavity Surface-Emitting Laser (VCSEL)
%> operating at 1060nm, motivated by Lumentum's optical scale-up demonstration
%> at OFC 2026.  The 1060nm platform targets AI infrastructure rack-level
%> interconnects using protocols such as UCIe and PCIe over multimode fiber,
%> and provides improved speed capability, superior high-temperature performance,
%> and long-term reliability compared to conventional 850nm datacom VCSELs.
%>
%> This unit combines laser phase-noise generation and direct intensity
%> modulation in a single component.  The key physical effects modeled are:
%>
%> 1. **Semiconductor phase noise** — using PhaseNoiseModel_v1 in SCL mode,
%>    parameterized by the low-frequency (1/f) linewidth at 1 GHz, the
%>    high-frequency (Lorentzian-equivalent) linewidth, the relaxation
%>    resonance frequency, the damping factor, and the linewidth enhancement
%>    factor alpha.
%>
%> 2. **Transient frequency chirp** — instantaneous frequency shift
%>    proportional to d/dt[ln P] scaled by alpha/(4*pi).
%>
%> 3. **Relative Intensity Noise (RIN)** — white intensity fluctuations added
%>    to the optical power at a level specified by rin_dB [dB/Hz].  This
%>    represents laser partition noise and spontaneous emission noise.
%>
%> 4. **Modulation bandwidth limiting** — optional small-signal frequency
%>    response H(f) = fr²/(fr²-f²+j*gamma*f) applied to the drive waveform,
%>    capturing the relaxation resonance roll-off of directly modulated VCSELs.
%>
%> 5. **Temperature derating** — both the output power and relaxation
%>    resonance frequency degrade at elevated junction temperatures.  Linear
%>    derating coefficients are applied relative to a reference temperature.
%>
%> __Operating modes__
%>
%> * **Source mode** (nInputs = 0): Fs and Lnoise must be supplied in param.
%>   Acts as a free-running CW laser.
%>
%> * **Direct modulation mode** (nInputs = 1): Fs and Lnoise are read from
%>   the drive signal_interface.  The drive is normalised to [0,1] and used
%>   to modulate the optical intensity.  RIN, chirp, and optional bandwidth
%>   limiting are applied automatically.
%>
%> __Array support__
%>
%> nChannels records the number of VCSEL elements in the 2-D monolithic array
%> (co-packaged with host ASIC in the Lumentum OFC 2026 demo).  Each element
%> is modeled independently; nChannels does not change the signal dimensions
%> of a single traverse call.
%>
%> __Example (source / CW mode)__
%> @code
%>   param.vcsel.Fs      = 56e9;
%>   param.vcsel.Lnoise  = 2^14;
%>   param.vcsel.Power   = pwr(150, {0, 'dBm'});
%>
%>   vcsel = VCSEL_v1(param.vcsel);
%>   sig   = vcsel.traverse();
%> @endcode
%>
%> __Example (direct modulation, 112 Gbps PAM4 at 28 Gbaud)__
%> @code
%>   Fs = 112e9;  Rs = 28e9;  L = 2^16;
%>   t  = (0:L-1).'/Fs;
%>   %PAM4 symbols mapped to {0, 1/3, 2/3, 1}
%>   sym = randi([0 3], L, 1) / 3;
%>   driveSig = signal_interface(sym, struct('Fs', Fs, 'Rs', Rs, ...
%>                   'Fc', 0, 'P', pwr(30, {0, 'dBm'})));
%>
%>   param.vcsel.Power          = pwr(150, {0, 'dBm'});
%>   param.vcsel.alpha          = 3;
%>   param.vcsel.fr             = 20e9;
%>   param.vcsel.bwLimitEnabled = true;
%>   param.vcsel.operatingTemp  = 85;   % deg C (junction)
%>
%>   vcsel  = VCSEL_v1(param.vcsel);
%>   optSig = vcsel.traverse(driveSig);
%> @endcode
%>
%> __References__
%>
%> * \anchor Lumentum2026 [1] Lumentum, "Showcases Breakthrough Optical Scale-Up
%>   Demonstration at OFC 2026 Using VCSEL Technology," press release, March 2026.
%>
%> * \anchor Coldren [2] L. A. Coldren and S. W. Corzine, "Diode Lasers and
%>   Photonic Integrated Circuits," Wiley, 1995.
%>
%> * \anchor Agrawal [3] G. P. Agrawal and N. K. Dutta, "Semiconductor Lasers,"
%>   2nd ed., Van Nostrand Reinhold, 1993.
%>
%> * \anchor Tatum [4] J. A. Tatum et al., "VCSEL-Based Interconnects for Current
%>   and Future Data Centers," J. Lightw. Technol., vol. 33, pp. 727-732, 2015.
%>
%> @author Robochameleon contributor
%>
%> @see Laser_v1, PhaseNoiseModel_v1, EML_v1, MMFChannel_v1
%>
%> @version 2
classdef VCSEL_v1 < unit

    properties
        %> Number of inputs (0: source/CW, 1: direct modulation)
        nInputs;
        %> Number of outputs
        nOutputs = 1;

        %> Carrier frequency [Hz]. Default: 1060 nm
        Fc = const.c/1060e-9;
        %> Output power at reference temperature [pwr object]
        Power = pwr(inf, 0);

        %> Sampling frequency [Hz] — required in source mode
        Fs;
        %> Symbol rate [Hz]
        Rs = 1;
        %> Signal length [samples] — required in source mode
        Lnoise;

        % --- Semiconductor laser noise parameters (SCL mode) ---
        %> Linewidth enhancement factor (Henry factor) — sets transient chirp [unitless]
        alpha = 3;
        %> Relaxation resonance frequency at reference temperature [Hz]
        fr = 15e9;
        %> Damping factor [s]
        K = 0.3e-9;
        %> Low-frequency (1/f) equivalent linewidth at 1 GHz [Hz]
        LFLW1GHZ = 500e6;
        %> High-frequency (Lorentzian-equivalent) linewidth [Hz]
        HFLW = 100e6;

        % --- Relative Intensity Noise ---
        %> RIN spectral density [dB/Hz]. Default: -130 dB/Hz (typical 1060nm VCSEL)
        rin_dB = -130;

        % --- Temperature derating ---
        %> Current junction operating temperature [deg C]
        operatingTemp = 25;
        %> Reference temperature for nominal parameters [deg C]
        refTemp = 25;
        %> Power derating coefficient [dB/deg C]. Default: 0.04 dB/°C
        tempCoeff_Power = 0.04;
        %> Relaxation resonance frequency derating [fractional/deg C]. Default: 0.003/°C
        tempCoeff_fr = 0.003;
        %> Maximum rated junction operating temperature [deg C]
        maxTemp = 150;

        % --- Modulation bandwidth limiting ---
        %> Enable small-signal modulation frequency response limiting. Default: false
        bwLimitEnabled = false;

        % --- Array configuration ---
        %> Number of VCSEL elements in the 2-D monolithic array
        nChannels = 1;

        %> Internal phase noise model (PhaseNoiseModel_v1)
        model;
        %> FM noise PSD length
        L;
    end

    methods

        %> @brief Class constructor
        %>
        %> @param param.Fc              Carrier frequency [Hz]. [Default: const.c/1060e-9]
        %> @param param.Power           Output power (pwr object). [Default: pwr(inf,0)]
        %> @param param.Fs              Sampling frequency [Hz]. Required in source mode.
        %> @param param.Rs              Symbol rate [Hz]. [Default: 1]
        %> @param param.Lnoise          Signal length [samples]. Required in source mode.
        %> @param param.alpha           Linewidth enhancement factor. [Default: 3]
        %> @param param.fr              Relaxation resonance frequency [Hz]. [Default: 15e9]
        %> @param param.K               Damping factor [s]. [Default: 0.3e-9]
        %> @param param.LFLW1GHZ        1/f linewidth at 1 GHz [Hz]. [Default: 500e6]
        %> @param param.HFLW            High-frequency linewidth [Hz]. [Default: 100e6]
        %> @param param.rin_dB          RIN spectral density [dB/Hz]. [Default: -130]
        %> @param param.operatingTemp   Junction temperature [deg C]. [Default: 25]
        %> @param param.refTemp         Reference temperature [deg C]. [Default: 25]
        %> @param param.tempCoeff_Power Power derating [dB/deg C]. [Default: 0.04]
        %> @param param.tempCoeff_fr    fr derating [fractional/deg C]. [Default: 0.003]
        %> @param param.maxTemp         Maximum operating temperature [deg C]. [Default: 150]
        %> @param param.bwLimitEnabled  Enable bandwidth limiting. [Default: false]
        %> @param param.nChannels       Array element count. [Default: 1]
        %>
        %> @retval obj  An instance of VCSEL_v1
        function obj = VCSEL_v1(param)
            REQUIRED_PARAMS = {};
            QUIET_PARAMS = {'Fs', 'Lnoise', 'model', 'nInputs', 'nOutputs', ...
                'L', 'draw', 'Power', 'results', 'label'};

            if isfield(param, 'Fs') && isfield(param, 'Lnoise')
                obj.Fs     = param.Fs;
                obj.Lnoise = param.Lnoise;
                obj.nInputs = 0;
            else
                robolog(['Fs and/or Lnoise not specified. VCSEL_v1 operates in ' ...
                    'direct modulation mode: parameters taken from drive signal.'], 'NFO0');
                obj.nInputs = 1;
            end

            param.Power = paramdefault(param, 'Power', pwr(inf, 0));
            obj.setparams(param, REQUIRED_PARAMS, QUIET_PARAMS);

            % Validate temperature
            if obj.operatingTemp > obj.maxTemp
                robolog(sprintf(['Operating temperature (%.0f°C) exceeds maximum ' ...
                    'rated temperature (%.0f°C).'], obj.operatingTemp, obj.maxTemp), 'WRN');
            end

            % Initialise semiconductor phase noise model
            param_model.type      = 'linear';
            param_model.LFLW1GHZ  = obj.LFLW1GHZ;
            param_model.HFLW      = obj.HFLW;
            param_model.fr        = obj.fr;
            param_model.K         = obj.K;
            param_model.alpha     = obj.alpha;
            param_model.Lpsd      = paramdefault(param, {'L', 'Lir'}, 2^11);

            obj.model = PhaseNoiseModel_v1(param_model);
            obj.draw  = paramdefault(param, 'draw', 0);
        end

        %> @brief Traverse function
        %>
        %> In source mode (nInputs=0) returns a CW optical field with
        %> semiconductor phase noise and RIN.
        %>
        %> In direct modulation mode (nInputs=1) accepts a real drive
        %> signal_interface and returns a modulated optical field with
        %> phase noise, chirp, RIN, optional bandwidth limiting, and
        %> temperature derating applied.
        %>
        %> @param varargin  (optional) Drive signal_interface in modulation mode
        %>
        %> @retval out  Optical signal_interface at obj.Fc (1060nm by default)
        function out = traverse(obj, varargin)
            if obj.nInputs == 1 && isempty(varargin)
                robolog('VCSEL_v1 is in direct modulation mode but received no drive signal.', 'ERR');
            end
            if obj.nInputs == 0 && ~isempty(varargin)
                robolog('VCSEL_v1 is in CW/source mode but received an unexpected input.', 'ERR');
            end

            % Pull signal parameters from drive in modulation mode
            if obj.nInputs == 1
                drive = varargin{1};
                if drive.N > 1 || ~isreal(drive.get)
                    robolog('Drive signal must be real-valued and single-column.', 'ERR');
                end
                obj.Fs     = drive.Fs;
                obj.Rs     = drive.Rs;
                obj.Lnoise = drive.L;
            end

            % Apply temperature derating
            deltaT     = obj.operatingTemp - obj.refTemp;
            Power_derated = obj.Power - obj.tempCoeff_Power * deltaT;   % pwr subtraction = dB loss
            fr_derated    = obj.fr * (1 - obj.tempCoeff_fr * max(deltaT, 0));
            fr_derated    = max(fr_derated, 1e9);    % floor at 1 GHz

            % Update phase noise model frequency axis
            obj.model.MinFreq = obj.Fs / obj.model.Lpsd;
            obj.model.MaxFreq = obj.Fs / 2;

            % Generate semiconductor phase noise
            Lnoise_gen = ceil((obj.Lnoise + 2*obj.model.Lpsd) / 2);
            [FMnoiseCal, ~] = obj.model.genPSD();
            pn = obj.genPhaseNoise(FMnoiseCal, Lnoise_gen);
            pn = pn(1:obj.Lnoise);

            % Generate RIN noise (white, added to intensity)
            rin_lin    = 10^(obj.rin_dB / 10);        % linear RIN [1/Hz]
            rin_sigma  = sqrt(rin_lin * obj.Fs / 2);  % per-sample amplitude std
            rin_noise  = rin_sigma * randn(obj.Lnoise, 1);

            P_total = Power_derated.Ptot('W');

            if obj.nInputs == 0
                % CW mode: constant intensity + phase noise + RIN
                P_inst = P_total .* max(1 + rin_noise, 0);
                field  = sqrt(P_inst) .* exp(1j .* pn);
                P_out  = Power_derated;

            else
                % Direct modulation mode
                driveWfm = drive.get();
                driveWfm = driveWfm(:);

                % Normalise drive to [0, 1]
                d_min = min(driveWfm);
                d_max = max(driveWfm);
                if d_max == d_min
                    driveNorm = ones(size(driveWfm));
                else
                    driveNorm = (driveWfm - d_min) ./ (d_max - d_min);
                end

                % Optional: apply small-signal modulation frequency response
                % H(f) = fr^2 / (fr^2 - f^2 + j*gamma*f)
                if obj.bwLimitEnabled
                    driveNorm = obj.applyModBandwidth(driveNorm, fr_derated);
                    driveNorm = max(min(driveNorm, 1), 0);
                end

                % Instantaneous optical power with RIN
                P_inst = P_total .* driveNorm .* max(1 + rin_noise, 0);
                P_inst = max(P_inst, 0);

                % Transient chirp: Df = alpha/(4*pi) * d/dt[ln(P)]
                logP      = log(max(P_inst, eps));
                dlogP_dt  = gradient(logP) .* obj.Fs;
                df_chirp  = (obj.alpha / (4*pi)) .* dlogP_dt;
                phi_chirp = cumsum(2*pi .* df_chirp ./ obj.Fs);

                % Combined field
                field = sqrt(P_inst) .* exp(1j .* (pn + phi_chirp));

                % Output power object
                P_mean_W   = mean(P_inst);
                P_mean_dBm = 10*log10(P_mean_W * 1e3 + eps);
                SNR_out    = min(Power_derated.SNR, ...
                                 paramdefault(struct(), 'x', 150));
                P_out = pwr(SNR_out, {P_mean_dBm, 'dBm'});
            end

            % Store derating results
            obj.results.fr_derated    = fr_derated;
            obj.results.Power_derated = Power_derated.Ptot('dBm');
            obj.results.deltaT        = deltaT;

            out = signal_interface(field(:), ...
                struct('Fs', obj.Fs, 'Rs', obj.Rs, 'P', P_out, 'Fc', obj.Fc));
        end

    end

    methods (Access = private)

        %> @brief Apply small-signal modulation bandwidth H(f)
        %>
        %> H(f) = fr^2 / (fr^2 - f^2 + j*gamma*f), gamma = K * fr^2
        %>
        %> @param x     Input drive waveform (normalised, real)
        %> @param fr    Relaxation resonance frequency [Hz]
        %> @retval y    Bandwidth-limited drive waveform
        function y = applyModBandwidth(obj, x, fr)
            N    = length(x);
            f    = ((0:N-1) - N/2).' .* (obj.Fs/N);
            f(f == 0) = eps;
            gamma = obj.K * fr^2;
            H = fr^2 ./ (fr^2 - f.^2 + 1j .* gamma .* f);
            H = fftshift(H);
            X = fft(x, N);
            y = real(ifft(H .* X, N));
        end

        %> @brief Generate phase noise time sequence from FM noise PSD
        %>
        %> @param FMnoiseCal  FM noise PSD from PhaseNoiseModel_v1.genPSD
        %> @param Lnoise_gen  Samples to generate before trimming
        %>
        %> @retval pn  Phase noise sequence [rad]
        function pn = genPhaseNoise(obj, FMnoiseCal, Lnoise_gen)
            freqs = [-flipud(obj.model.FMfreq); 0; obj.model.FMfreq];
            time  = linspace(-obj.model.Lpsd, obj.model.Lpsd, ...
                             2*obj.model.Lpsd + 1) ./ obj.Fs;
            H_FN = FMnoiseCal(:);
            if length(H_FN) > 1
                H_FN = [flipud(H_FN(:)); 0; H_FN(:)] / 2;
                H_FN = sqrt(H_FN);
                h_fn = Laser_v1.idft(freqs, H_FN, time);
                h_fn = real(h_fn(:));
            else
                h_fn = obj.Fs * sqrt(H_FN / 2);
            end
            noise = awgn(zeros(2*Lnoise_gen, 1), 0) / sqrt(obj.Fs);
            fn    = conv(noise, h_fn, 'valid');
            pn    = cumsum(2*pi .* fn ./ obj.Fs);
        end

    end

end

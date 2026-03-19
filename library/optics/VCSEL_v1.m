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
%> 2. **Transient frequency chirp** — when the drive current changes the
%>    instantaneous photon density, the carrier density, and therefore the
%>    refractive index, track it.  This causes an instantaneous frequency shift
%>    (chirp) proportional to the time-derivative of the logarithm of the
%>    output power, scaled by alpha/(4*pi).  Only the transient (dynamic)
%>    chirp term is included; adiabatic chirp is considered negligible for
%>    the short reach (<100 m) multimode fiber links targeted by this platform.
%>
%> __Operating modes__
%>
%> * **Source mode** (nInputs = 0): Fs and Lnoise must be supplied in param.
%>   The unit acts as a free-running CW laser — useful for LO or back-to-back
%>   system studies.
%>
%> * **Direct modulation mode** (nInputs = 1): Fs and Lnoise are read from the
%>   drive signal_interface.  The drive waveform (real-valued) is normalised to
%>   [0, 1] and used to modulate the optical intensity.  Transient chirp is
%>   added automatically.
%>
%> __Array support__
%>
%> The nChannels property records how many VCSEL elements are in the monolithic
%> 2-D array (as in the Lumentum co-packaged demo).  Each element is modeled
%> independently; nChannels is informational and does not change the signal
%> dimensions of a single traverse call.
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
%> __Example (direct modulation mode)__
%> @code
%>   % Build a drive signal (NRZ-like square wave at 10 Gbaud)
%>   Fs = 56e9;  Rs = 10e9;  L = 2^14;
%>   t  = (0:L-1).'/Fs;
%>   driveData = double(sin(2*pi*Rs*t) > 0);      % {0,1} NRZ
%>   driveSig  = signal_interface(driveData, ...
%>                   struct('Fs', Fs, 'Rs', Rs, 'Fc', 0, ...
%>                          'P', pwr(30, {0, 'dBm'})));
%>
%>   param.vcsel.Power   = pwr(150, {0, 'dBm'});
%>   param.vcsel.alpha   = 3;
%>   param.vcsel.fr      = 15e9;
%>
%>   vcsel   = VCSEL_v1(param.vcsel);
%>   optSig  = vcsel.traverse(driveSig);
%> @endcode
%>
%> __References__
%>
%> * \anchor Lumentum2026 [1] Lumentum, "Showcases Breakthrough Optical
%>   Scale-Up Demonstration at OFC 2026 Using VCSEL Technology," press
%>   release, March 2026.
%>
%> * \anchor Coldren [2] L. A. Coldren and S. W. Corzine, "Diode Lasers and
%>   Photonic Integrated Circuits," Wiley, 1995.
%>
%> * \anchor Agrawal [3] G. P. Agrawal and N. K. Dutta, "Semiconductor
%>   Lasers," 2nd ed., Van Nostrand Reinhold, 1993.
%>
%> @author Robochameleon contributor
%>
%> @see Laser_v1, PhaseNoiseModel_v1, IntensityModulator_v1
%>
%> @version 1
classdef VCSEL_v1 < unit

    properties
        %> Number of inputs (0: source/CW, 1: direct modulation)
        nInputs;
        %> Number of outputs
        nOutputs = 1;

        %> Carrier frequency [Hz]. Default: 1060 nm
        Fc = const.c/1060e-9;
        %> Output power [pwr object]
        Power = pwr(inf, 0);

        %> Sampling frequency [Hz] — required in source mode
        Fs;
        %> Symbol rate [Hz]
        Rs = 1;
        %> Signal length [samples] — required in source mode
        Lnoise;

        % Semiconductor laser noise parameters (SCL mode of PhaseNoiseModel_v1)
        %> Linewidth enhancement factor (Henry factor) — sets transient chirp [unitless]
        alpha = 3;
        %> Relaxation resonance frequency [Hz]
        fr = 15e9;
        %> Damping factor [s]
        K = 0.3e-9;
        %> Low-frequency (1/f) equivalent linewidth at 1 GHz [Hz]
        LFLW1GHZ = 500e6;
        %> High-frequency (Lorentzian-equivalent) linewidth [Hz]
        HFLW = 100e6;

        %> Number of VCSEL elements in the 2-D monolithic array
        nChannels = 1;
        %> Maximum rated junction operating temperature [deg C]
        maxTemp = 150;

        %> Internal phase noise model (PhaseNoiseModel_v1)
        model;
        %> FM noise PSD length
        L;
    end

    methods

        %> @brief Class constructor
        %>
        %> Constructs a VCSEL_v1 object.  If param.Fs and param.Lnoise are
        %> both provided the unit acts as a CW source (nInputs=0).  Otherwise
        %> it expects a real drive signal_interface as its single traverse
        %> input (nInputs=1).
        %>
        %> @param param.Fc         Carrier frequency [Hz]. [Default: const.c/1060e-9]
        %> @param param.Power      Output power (pwr object). [Default: pwr(inf,0)]
        %> @param param.Fs         Sampling frequency [Hz]. Required in source mode.
        %> @param param.Rs         Symbol rate [Hz]. [Default: 1]
        %> @param param.Lnoise     Signal length [samples]. Required in source mode.
        %> @param param.alpha      Linewidth enhancement factor [unitless]. [Default: 3]
        %> @param param.fr         Relaxation resonance frequency [Hz]. [Default: 15e9]
        %> @param param.K          Damping factor [s]. [Default: 0.3e-9]
        %> @param param.LFLW1GHZ  1/f linewidth at 1 GHz [Hz]. [Default: 500e6]
        %> @param param.HFLW       High-frequency linewidth [Hz]. [Default: 100e6]
        %> @param param.nChannels  Number of VCSEL elements in the array. [Default: 1]
        %> @param param.maxTemp    Maximum operating temperature [deg C]. [Default: 150]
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
                robolog(['Fs and/or Lnoise not specified. VCSEL_v1 will operate in ' ...
                    'direct modulation mode: signal parameters are taken from the ' ...
                    'drive signal_interface input.'], 'NFO0');
                obj.nInputs = 1;
            end

            param.Power = paramdefault(param, 'Power', pwr(inf, 0));

            obj.setparams(param, REQUIRED_PARAMS, QUIET_PARAMS);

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
        %> In source mode (nInputs=0) no arguments are needed: a CW optical
        %> field with semiconductor phase noise is generated and returned.
        %>
        %> In direct modulation mode (nInputs=1) a real drive signal_interface
        %> is expected.  The drive is normalised to [0,1] and used to modulate
        %> the optical intensity.  Transient chirp is added according to the
        %> linewidth enhancement factor alpha.
        %>
        %> @param varargin  (optional) Drive signal_interface in modulation mode
        %>
        %> @retval out  Optical signal_interface at obj.Fc (1060 nm by default)
        function out = traverse(obj, varargin)
            %-- Validate input count
            if obj.nInputs == 1 && isempty(varargin)
                robolog('VCSEL_v1 is in direct modulation mode but received no drive signal.', 'ERR');
            end
            if obj.nInputs == 0 && ~isempty(varargin)
                robolog('VCSEL_v1 is in CW/source mode but received an unexpected input.', 'ERR');
            end

            %-- Pull signal parameters from drive in modulation mode
            if obj.nInputs == 1
                drive = varargin{1};
                if drive.N > 1 || ~isreal(drive.get)
                    robolog('Drive signal must be real-valued and single-column.', 'ERR');
                end
                obj.Fs     = drive.Fs;
                obj.Rs     = drive.Rs;
                obj.Lnoise = drive.L;
            end

            %-- Update phase noise model frequency axis
            obj.model.MinFreq = obj.Fs / obj.model.Lpsd;
            obj.model.MaxFreq = obj.Fs / 2;

            %-- Generate semiconductor phase noise (FM noise → phase noise)
            Lnoise_gen = ceil((obj.Lnoise + 2*obj.model.Lpsd) / 2);
            obj.model.MinFreq = obj.Fs / obj.model.Lpsd;
            obj.model.MaxFreq = obj.Fs / 2;
            [FMnoiseCal, ~] = obj.model.genPSD();
            pn = obj.genPhaseNoise(FMnoiseCal, Lnoise_gen);
            pn = pn(1:obj.Lnoise);

            %-- Build the optical field
            P_total = obj.Power.Ptot('W');

            if obj.nInputs == 0
                % CW mode: constant intensity + phase noise
                field = sqrt(P_total) .* exp(1j .* pn);
                P_out = obj.Power;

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

                % Instantaneous optical power (proportional to normalised drive)
                P_inst = P_total .* driveNorm;
                P_inst = max(P_inst, 0);    % physical: no negative power

                % Transient chirp: Df = alpha/(4*pi) * d/dt[ln(P)]
                % Use gradient for symmetric finite differences; guard ln(0)
                logP = log(max(P_inst, eps));
                dlogP_dt = gradient(logP) .* obj.Fs;   % d/dt via chain rule
                df_chirp  = (obj.alpha / (4*pi)) .* dlogP_dt;

                % Integrate chirp to phase
                phi_chirp = cumsum(2*pi .* df_chirp ./ obj.Fs);

                % Combined field
                field = sqrt(P_inst) .* exp(1j .* (pn + phi_chirp));

                % Compute mean output power for the pwr object
                P_mean_W  = mean(P_inst);
                P_mean_dBm = 10*log10(P_mean_W * 1e3 + eps);

                % Propagate SNR: combine laser noise with drive noise
                if isfinite(obj.Power.SNR)
                    SNR_laser = obj.Power.SNR;
                else
                    SNR_laser = 150;
                end
                if isfinite(drive.P.SNR)
                    SNR_out = 10*log10(10^(SNR_laser/10) + 10^(drive.P.SNR/10));
                    SNR_out = min(SNR_laser, drive.P.SNR);
                else
                    SNR_out = SNR_laser;
                end
                P_out = pwr(SNR_out, {P_mean_dBm, 'dBm'});
            end

            out = signal_interface(field(:), ...
                struct('Fs', obj.Fs, 'Rs', obj.Rs, 'P', P_out, 'Fc', obj.Fc));
        end

    end

    methods (Access = private)

        %> @brief Generate phase noise time sequence from FM noise PSD
        %>
        %> @param FMnoiseCal  FM noise PSD vector from PhaseNoiseModel_v1.genPSD
        %> @param Lnoise_gen  Number of samples to generate (before trimming)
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

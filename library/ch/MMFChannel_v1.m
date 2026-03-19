%> @file MMFChannel_v1.m
%> @brief Multimode fiber channel model for 1060nm VCSEL-based scale-up links
%>
%> @class MMFChannel_v1
%> @brief Multimode fiber (MMF) channel model
%>
%> @ingroup physModels
%>
%> Models a multimode optical fiber channel optimised for the analysis of
%> 1060nm VCSEL-based optical scale-up interconnects (AI rack-level, UCIe/PCIe
%> over MMF).  The key impairments modeled are:
%>
%> 1. **Modal dispersion / bandwidth** — Overfilled-launch (OFL) bandwidth
%>    or Effective Modal Bandwidth (EMB, laser-launch) are expressed as a
%>    bandwidth-distance product [MHz·km].  A first-order Gaussian low-pass
%>    filter with 3 dB bandwidth = EMB / length is applied:
%>
%>       H(f) = exp(-0.5 * (f / f_3dB)^2)
%>
%>    where f_3dB = EMB_MHz_km * 1e6 / length_km.
%>
%> 2. **Attenuation** — Wavelength- and fiber-type-dependent loss [dB/km].
%>    A built-in lookup table covers OM3/OM4/OM5 at 850nm and 1060nm:
%>    1060nm operation on OM4 has ~0.8 dB/km vs ~0.5 dB/km at 850nm.
%>
%> 3. **Modal noise / mode partition noise** — Optional additive white Gaussian
%>    noise representing mode-dependent effects, parameterized as an equivalent
%>    modal noise floor [dB below signal].
%>
%> __Fiber type lookup table (EMB at laser launch, 3σ spec)__
%>
%> | Type | EMB@850nm | EMB@1060nm (est.) | Loss@850nm | Loss@1060nm |
%> |------|-----------|-------------------|------------|-------------|
%> | OM3  | 2000      | 1400              | 0.55       | 0.80        |
%> | OM4  | 4700      | 3300              | 0.50       | 0.80        |
%> | OM5  | 4700*     | 2470              | 0.50       | 0.80        |
%>
%> * OM5 EMB at 850nm matches OM4; OM5 is additionally specified at 953nm (2470 MHz·km).
%>   Values at 1060nm are engineering estimates; 1060nm MMF standards are evolving.
%>
%> __Example__
%> @code
%>   param.mmf.length     = 0.1;      % 100 m
%>   param.mmf.fiberType  = 'OM4';
%>   param.mmf.wavelength = 1060;     % nm
%>
%>   mmf    = MMFChannel_v1(param.mmf);
%>   sigOut = mmf.traverse(sigIn);
%> @endcode
%>
%> __References__
%>
%> * \anchor IEC11801 [1] IEC 11801-1 / IEEE 802.3, OM4/OM5 fiber specifications.
%>
%> * \anchor Pepeljugoski [2] P. Pepeljugoski et al., "Modeling and simulation of
%>   next-generation multimode fiber links," J. Lightw. Technol., vol. 21, 2003.
%>
%> * \anchor Okonkwo [3] C. Okonkwo et al., "Advances in multimode fiber links
%>   towards 1 Tb/s capacity," J. Lightw. Technol., vol. 38, 2020.
%>
%> @author Robochameleon contributor
%>
%> @see VCSEL_v1, LinChBulk_v1
%>
%> @version 1
classdef MMFChannel_v1 < unit

    properties
        %> Number of inputs
        nInputs = 1;
        %> Number of outputs
        nOutputs = 1;

        %> Fiber length [km]. Default: 0.1 km (100 m, typical scale-up)
        length = 0.1;
        %> Fiber grade ['OM3' | 'OM4' | 'OM5']. Default: 'OM4'
        fiberType = 'OM4';
        %> Operating wavelength [nm]. Default: 1060 nm
        wavelength = 1060;

        %> Effective Modal Bandwidth [MHz*km]. NaN = use lookup table.
        modalBandwidth = nan;
        %> Fiber attenuation [dB/km]. NaN = use lookup table.
        attenuation = nan;

        %> Modal noise floor [dB below signal]. Default: -30 dB
        modalNoiseFloor = -30;
        %> Enable modal noise. Default: false
        modalNoiseEnabled = false;

        %> Filter order for modal dispersion Gaussian LPF. Default: 1 (Gaussian)
        filterOrder = 1;
    end

    methods

        %> @brief Class constructor
        %>
        %> @param param.length           Fiber length [km]. [Default: 0.1]
        %> @param param.fiberType        Fiber grade string. [Default: 'OM4']
        %> @param param.wavelength       Wavelength [nm]. [Default: 1060]
        %> @param param.modalBandwidth   EMB [MHz*km]. NaN = lookup. [Default: NaN]
        %> @param param.attenuation      Loss [dB/km]. NaN = lookup. [Default: NaN]
        %> @param param.modalNoiseFloor  Modal noise level [dBc]. [Default: -30]
        %> @param param.modalNoiseEnabled Enable modal noise. [Default: false]
        %>
        %> @retval obj  An instance of MMFChannel_v1
        function obj = MMFChannel_v1(param)
            obj.setparams(param);
        end

        %> @brief Traverse function — propagate signal through multimode fiber
        %>
        %> @param in    Input optical signal_interface (typically from VCSEL_v1)
        %>
        %> @retval out  Output signal after modal dispersion, attenuation,
        %>             and optional modal noise
        function out = traverse(obj, in)
            % Resolve fiber parameters from lookup table if not provided
            [emb, loss_dBkm] = obj.lookupFiberParams();

            % --- 1. Modal dispersion: Gaussian LPF ---
            % 3 dB bandwidth of the fiber channel [Hz]
            f_3dB = (emb * 1e6) / obj.length;      % Hz

            Nfft  = in.L;
            f_ax  = ((0:Nfft-1) - floor(Nfft/2)).' .* (in.Fs / Nfft);
            % Gaussian LPF: H(f) = exp(-0.5*(f/f_3dB)^2 * ln2*2) so that H(f_3dB)=0.5
            H_modal = exp(-log(2) .* (f_ax ./ f_3dB).^(2*obj.filterOrder));
            H_modal = fftshift(H_modal);

            E_in  = in.get();
            Eout  = zeros(size(E_in));
            for col = 1:in.N
                Eout(:,col) = ifft(H_modal .* fft(E_in(:,col), Nfft), Nfft);
            end

            % --- 2. Attenuation ---
            loss_lin = 10^(-loss_dBkm * obj.length / 20);
            Eout = Eout * loss_lin;

            % --- 3. Optional modal noise ---
            if obj.modalNoiseEnabled
                mn_lin   = 10^(obj.modalNoiseFloor / 10);
                P_sig    = mean(abs(Eout(:)).^2);
                P_mn     = P_sig * mn_lin;
                mn_noise = sqrt(P_mn/2) .* (randn(size(Eout)) + 1j*randn(size(Eout)));
                Eout     = Eout + mn_noise;
            end

            % --- Update power object ---
            total_loss_dB = loss_dBkm * obj.length;   % just fiber loss for SNR
            PCol_out = in.PCol;
            for col = 1:in.N
                PCol_out(col) = pwr(in.PCol(col).SNR, ...
                    {in.PCol(col).Ptot('dBm') - total_loss_dB, 'dBm'});
            end

            out = signal_interface(Eout, struct('Fs', in.Fs, 'Rs', in.Rs, ...
                'PCol', PCol_out, 'Fc', in.Fc));

            % Store diagnostic results
            obj.results.EMB_MHz_km   = emb;
            obj.results.loss_dBkm    = loss_dBkm;
            obj.results.f_3dB_GHz    = f_3dB / 1e9;
            obj.results.totalLoss_dB = total_loss_dB;
        end

    end

    methods (Access = private)

        %> @brief Look up EMB and attenuation from built-in table
        %>
        %> @retval emb        Effective Modal Bandwidth [MHz*km]
        %> @retval loss_dBkm  Fiber attenuation [dB/km]
        function [emb, loss_dBkm] = lookupFiberParams(obj)
            % Lookup table: [EMB_850, EMB_1060, loss_850, loss_1060] per fiber type
            lut = struct( ...
                'OM3', [2000, 1400, 0.55, 0.80], ...
                'OM4', [4700, 3300, 0.50, 0.80], ...
                'OM5', [4700, 2470, 0.50, 0.80]);

            if ~isfield(lut, obj.fiberType)
                robolog(sprintf('Unknown fiberType "%s"; defaulting to OM4.', ...
                    obj.fiberType), 'WRN');
                row = lut.OM4;
            else
                row = lut.(obj.fiberType);
            end

            % Select 850 nm or 1060 nm column
            if obj.wavelength < 950
                col_emb  = 1;
                col_loss = 3;
            else
                col_emb  = 2;
                col_loss = 4;
            end

            % Override from user if provided
            if isnan(obj.modalBandwidth)
                emb = row(col_emb);
            else
                emb = obj.modalBandwidth;
            end

            if isnan(obj.attenuation)
                loss_dBkm = row(col_loss);
            else
                loss_dBkm = obj.attenuation;
            end
        end

    end

end

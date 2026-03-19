%> @file OCS_v1.m
%> @brief Optical Circuit Switch model for scale-up and scale-out AI fabrics
%>
%> @class OCS_v1
%> @brief Optical Circuit Switch (OCS) model
%>
%> @ingroup physModels
%>
%> Models an N-port Optical Circuit Switch (OCS) as a transparent, reconfigurable
%> optical routing element.  OCS-based fabrics are a key enabling technology for
%> both AI scale-up (intra-rack, pod-level) and scale-out (inter-rack, datacenter)
%> interconnect architectures, as they allow any-to-any optical connectivity with
%> wavelength transparency and without O/E/O conversion.
%>
%> __Technology variants__
%>
%> | Type          | switchingTime | insertionLoss | Ports | Target |
%> |---------------|---------------|---------------|-------|--------|
%> | MEMS          | 1–10 ms       | 1–3 dB        | <1000 | Scale-out fabric |
%> | LiNbO3        | <1 ns         | 3–6 dB        | <32   | Scale-up, burst |
%> | Semiconductor | <1 ns         | 5–10 dB       | <64   | Scale-up, fast |
%> | Liquid crystal| 1–10 ms       | 2–5 dB        | <256  | Wavelength selective |
%>
%> __Physical model__
%>
%> The traverse function models a single optical path through the switch:
%>
%> 1. **Insertion loss** — applied as a flat amplitude attenuation.
%>
%> 2. **Crosstalk** — a fraction of the total input power leaks into the
%>    routed port from all other N-1 input ports.  Modeled as additive
%>    white Gaussian noise at the crosstalk level relative to the signal:
%>
%>       P_XT = P_signal * (N-1) * 10^(crosstalk_dB/10)
%>
%> 3. **Polarization-dependent loss (PDL)** — optional flat PDL applied to
%>    the signal; induces a power difference between polarization components.
%>
%> __Routing__
%>
%> The obj.routingTable (nPorts × 2 matrix of [input_port, output_port] pairs)
%> is informational: it records the switch configuration but does not affect
%> the signal-level traverse, which always models one optical path.
%> System-level simulations build the topology and call traverse per path.
%>
%> __Example (scale-out fabric hop)__
%> @code
%>   param.ocs.nPorts        = 128;
%>   param.ocs.insertionLoss = 1.5;   % dB (MEMS type)
%>   param.ocs.crosstalk     = -50;   % dBc
%>   param.ocs.switchingType = 'MEMS';
%>   param.ocs.switchingTime = 5e-3;  % 5 ms
%>
%>   ocs = OCS_v1(param.ocs);
%>   sigOut = ocs.traverse(sigIn);
%> @endcode
%>
%> __References__
%>
%> * \anchor Farrington [1] N. Farrington et al., "Helios: A Hybrid Electrical/
%>   Optical Switch Architecture for Modular Data Centers," SIGCOMM 2010.
%>
%> * \anchor Liu [2] G. Liu et al., "Optical Circuit Switch Based Flat Datacenter
%>   Networks," J. Lightw. Technol., vol. 40, 2022.
%>
%> * \anchor Chen [3] M. Chen et al., "TOPOOPT: Co-Optimizing Network Topology
%>   and Parallelization Strategy for Distributed Training," NSDI 2023.
%>
%> @author Robochameleon contributor
%>
%> @see EML_v1, VCSEL_v1, MMFChannel_v1
%>
%> @version 1
classdef OCS_v1 < unit

    properties
        %> Number of inputs
        nInputs = 1;
        %> Number of outputs
        nOutputs = 1;

        %> Total switch port count (N×N). Default: 64
        nPorts = 64;
        %> Insertion loss for the routed path [dB]. Default: 1.5 dB
        insertionLoss = 1.5;
        %> Port-to-port crosstalk [dBc]. Default: -50 dBc
        crosstalk = -50;
        %> Polarization-dependent loss [dB]. Default: 0.5 dB
        pdl = 0.5;

        %> Switch technology type ['MEMS' | 'LiNbO3' | 'semiconductor' | 'liquid_crystal']
        switchingType = 'MEMS';
        %> Reconfiguration / switching time [s]. Default: 5e-3 s (MEMS)
        switchingTime = 5e-3;

        %> Wavelength transparency range [m m] (lambda_min, lambda_max)
        wavelengthRange = [1260e-9, 1625e-9];

        %> Routing table [N_active_paths × 2]: [input_port, output_port]
        routingTable = [];
    end

    methods

        %> @brief Class constructor
        %>
        %> @param param.nPorts          Switch port count (N×N). [Default: 64]
        %> @param param.insertionLoss   Path insertion loss [dB]. [Default: 1.5]
        %> @param param.crosstalk       Crosstalk level [dBc]. [Default: -50]
        %> @param param.pdl             Polarization-dependent loss [dB]. [Default: 0.5]
        %> @param param.switchingType   Technology type string. [Default: 'MEMS']
        %> @param param.switchingTime   Reconfiguration time [s]. [Default: 5e-3]
        %> @param param.wavelengthRange [lambda_min, lambda_max] [m]. [Default: O+C band]
        %> @param param.routingTable    Active routing pairs (optional).
        %>
        %> @retval obj  An instance of OCS_v1
        function obj = OCS_v1(param)
            obj.setparams(param);
            % Validate wavelength range
            if diff(obj.wavelengthRange) <= 0
                robolog('OCS_v1: wavelengthRange must be [lambda_min, lambda_max].', 'ERR');
            end
        end

        %> @brief Traverse function — propagate one optical path through the OCS
        %>
        %> Applies insertion loss and adds crosstalk noise.  The model assumes
        %> the signal is within the switch's transparency wavelength window.
        %>
        %> @param in    Input optical signal_interface
        %>
        %> @retval out  Output optical signal_interface after OCS propagation
        function out = traverse(obj, in)
            lambda = const.c / in.Fc;

            % Check wavelength transparency
            if lambda < obj.wavelengthRange(1) || lambda > obj.wavelengthRange(2)
                robolog(sprintf(['OCS_v1: Input wavelength %.0fnm is outside the ' ...
                    'transparency range [%.0f, %.0f]nm.'], ...
                    lambda*1e9, obj.wavelengthRange(1)*1e9, obj.wavelengthRange(2)*1e9), ...
                    'WRN');
            end

            % Insertion loss (amplitude)
            loss_lin = 10^(-obj.insertionLoss / 20);
            out = in * loss_lin;

            % Crosstalk noise: (N-1) interferers each at crosstalk_dBc below signal
            nInterferers = max(obj.nPorts - 1, 0);
            if nInterferers > 0 && obj.crosstalk < 0
                xt_lin  = 10^(obj.crosstalk / 10);
                P_sig_W = out.P.Ps('W');
                P_xt_W  = P_sig_W * nInterferers * xt_lin;
                xt_noise = sqrt(P_xt_W) .* ...
                    (randn(in.L, in.N) + 1j*randn(in.L, in.N)) ./ sqrt(2);
                Eout = out.get() + xt_noise;

                SNR_sig_dB = out.P.SNR;
                SNR_xt_dB  = 10*log10(P_sig_W / (P_xt_W + eps));
                SNR_out_dB = -10*log10(10^(-SNR_sig_dB/10) + 10^(-SNR_xt_dB/10));
                P_new = pwr(SNR_out_dB, {out.P.Ptot('dBm'), 'dBm'});
                out = signal_interface(Eout, struct('Fs', in.Fs, 'Rs', in.Rs, ...
                    'P', P_new, 'Fc', in.Fc));
            end

            % PDL (deterministic, reduces signal by pdl/2 dB in one axis)
            if obj.pdl > 0 && in.N == 2
                pdl_lin = [10^(-obj.pdl/20), 10^(obj.pdl/20)];   % split between axes
                pdl_lin = pdl_lin ./ mean(pdl_lin);               % power-neutral
                Epdl = out.get() .* pdl_lin;
                P_pdl = pwr.meanpwr(Epdl);
                PCol_out = [pwr(out.PCol(1).SNR, {P_pdl(1),'W'}), ...
                            pwr(out.PCol(2).SNR, {P_pdl(2),'W'})];
                out = signal_interface(Epdl, struct('Fs', in.Fs, 'Rs', in.Rs, ...
                    'PCol', PCol_out, 'Fc', in.Fc));
            end

            % Store results
            obj.results.insertionLoss_dB = obj.insertionLoss;
            obj.results.crosstalk_dBc    = obj.crosstalk;
            obj.results.nInterferers     = nInterferers;
            obj.results.lambda_nm        = lambda * 1e9;
        end

    end

end

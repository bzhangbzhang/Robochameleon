%> @file FrequencyOffsetCompensator_v1.m
%> @brief FFT-based carrier frequency offset (CFO) estimation and compensation.
%>
%> @class FrequencyOffsetCompensator_v1
%> @brief FFT-based CFO estimator for dual-polarization QAM signals.
%>
%> @ingroup coreDSP
%>
%> Estimates and corrects the carrier frequency offset (CFO) between the
%> transmitter laser and the local oscillator in a coherent receiver.
%> The estimation uses the 4th-power FFT method, which is valid for any
%> M-QAM or M-PSK signal with 4-fold rotational symmetry (i.e., M >= 4).
%>
%> __Algorithm (4th-power method)__
%>
%> For a signal corrupted only by a frequency offset Delta_f:
%>
%>   E(n) = A(n) * exp(j*(2*pi*Delta_f*n/Fs + phi_n))
%>
%> Raising to the 4th power removes the QPSK-like modulation (for QAM16,
%> the constellation has 4-fold symmetry):
%>
%>   E^4(n) ~ C * exp(j*4*2*pi*Delta_f*n/Fs)
%>
%> A peak appears in FFT(E^4) at f = 4*Delta_f.  The estimate is
%>   Delta_f_est = argmax( |FFT(E^4)| ) / 4
%>
%> For dual-polarization input the estimate is averaged over both
%> polarizations to reduce noise.
%>
%> __Compensation__
%>
%> After estimation, the correction ramp is applied:
%>   E_out(n) = E_in(n) * exp(-j * 2*pi * Delta_f_est * n / Fs)
%>
%> __Residual offset__
%>
%> Because the 4th-power method has a resolution of Fs/Nfft Hz and is
%> ambiguous modulo Fs/4, large offsets (> Fs/8) may alias.  Pass a
%> search_range (Hz) to restrict the search window.
%>
%> __Example__
%> @code
%> param.cfo.search_range = 3e9;   % Search ±3 GHz (default: Fs/8)
%> param.cfo.Nfft         = 2^20;  % FFT size for high resolution
%> param.cfo.plot         = true;
%> cfo = FrequencyOffsetCompensator_v1(param.cfo);
%> sig_out = cfo.traverse(sig_in);
%> fprintf('Estimated CFO: %.3f MHz\n', cfo.results.cfo_Hz/1e6);
%> @endcode
%>
%> __Results__
%> * cfo_Hz        - estimated CFO in Hz (positive = LO above Tx laser)
%> * cfo_per_pol   - per-polarization CFO estimate [Hz x 2]
%>
%> @author DSP Group
%> @version 1
classdef FrequencyOffsetCompensator_v1 < unit

    properties
        %> Number of inputs
        nInputs  = 1;
        %> Number of outputs
        nOutputs = 1;

        %> FFT size for spectrum estimation (0 = use signal length)
        Nfft         = 0;
        %> Frequency search range in Hz (0 = Fs/8 maximum)
        search_range = 0;
        %> Apply compensation after estimation {true | false}
        compensate   = true;
    end

    methods
        %> @brief Class constructor
        function obj = FrequencyOffsetCompensator_v1(param)
            if nargin < 1, param = struct(); end
            setparams(obj, param);
        end

        %> @brief Estimate and correct CFO
        %>
        %> @param in signal_interface at >= 2 Sa/sym
        %> @retval out CFO-corrected signal_interface
        function out = traverse(obj, in)
            Fs = in.Fs;
            E  = in.E;   % L x N (N=2 for dual-pol)
            L  = in.L;
            N  = in.N;

            % --- Choose FFT size ------------------------------------------
            Nfft = obj.Nfft;
            if Nfft == 0
                Nfft = 2^nextpow2(L);
            end

            % --- Search range in bins -------------------------------------
            max_range = Fs / 8;   % 4th-power method ambiguity limit
            if obj.search_range > 0
                search_range = min(obj.search_range, max_range);
            else
                search_range = max_range;
            end
            bin_range = round(search_range * Nfft / Fs);

            % --- Frequency axis -------------------------------------------
            f = (0:Nfft-1)' * (Fs/Nfft);
            f(f >= Fs/2) = f(f >= Fs/2) - Fs;   % centre around 0

            % --- Per-polarization CFO estimate ----------------------------
            cfo_per_pol = zeros(1, N);
            spectra     = zeros(Nfft, N);
            for k = 1:N
                % 4th power method
                E4        = E(:,k).^4;
                S         = abs(fft(E4, Nfft));

                % Restrict search window around DC in 4th-power domain
                % (f_peak in 4th-power domain = 4 * CFO)
                centre_bin = 1;   % DC is at bin 1 in MATLAB indexing
                % Build circular search index
                idx = mod((centre_bin-1-bin_range : centre_bin-1+bin_range), Nfft) + 1;
                S_win      = S * 0;
                S_win(idx) = S(idx);

                [~, peak_bin]  = max(S_win);
                f_peak_4th     = f(peak_bin);          % frequency in E^4 domain
                cfo_per_pol(k) = f_peak_4th / 4;       % actual CFO
                spectra(:, k)  = S;
            end

            % Average over polarizations
            cfo_Hz = mean(cfo_per_pol);

            % Save results
            obj.results.cfo_Hz      = cfo_Hz;
            obj.results.cfo_per_pol = cfo_per_pol;
            obj.results.f           = f;
            obj.results.spectra     = spectra;

            robolog('Estimated CFO = %.4f MHz (averaged over %d pol.)', ...
                'NFO', cfo_Hz/1e6, N);

            % --- Apply compensation ---------------------------------------
            if obj.compensate
                n    = (0:L-1)';
                corr = exp(-1j * 2*pi * cfo_Hz * n / Fs);
                E_out = bsxfun(@times, E, corr);
                out = in.set('E', E_out);
            else
                out = in;
            end

            % --- Plot -------------------------------------------------------
            if obj.draw
                obj.plotSpectrum(spectra, f, cfo_per_pol, cfo_Hz);
            end
        end
    end

    methods (Access = private)
        %> @brief Plot 4th-power spectrum and CFO estimate
        function plotSpectrum(obj, S, f, cfo_per_pol, cfo_mean)
            N = size(S, 2);
            figure('Name', 'CFO Estimation - 4th Power Spectrum');
            colors = {'b', 'r'};
            hold on;
            for k = 1:N
                plot(f/1e9, 10*log10(S(:,k)/max(S(:,k))), colors{k}, ...
                    'DisplayName', sprintf('Pol %d (CFO=%.2fMHz)', k, cfo_per_pol(k)/1e6));
                xline(4*cfo_per_pol(k)/1e9, '--', colors{k}, 'HandleVisibility','off');
            end
            xline(4*cfo_mean/1e9, 'k--', 'LineWidth', 2, ...
                'DisplayName', sprintf('Mean (CFO=%.2fMHz)', cfo_mean/1e6));
            xlabel('Frequency [GHz]  (4th-power domain)');
            ylabel('Normalized power [dB]');
            title('4th-Power CFO Estimation Spectrum');
            legend show;  grid on;
        end
    end
end

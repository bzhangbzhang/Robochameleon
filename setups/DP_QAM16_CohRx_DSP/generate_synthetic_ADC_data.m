% generate_synthetic_ADC_data.m
%
% Generate synthetic dual-polarization QAM16 ADC waveforms that mimic
% lab-captured oscilloscope data.  The output file can be loaded by
% LabADCDataLoader_v1 and processed by the DSP pipeline scripts.
%
% Impairments modelled:
%   - Additive white Gaussian noise (AWGN) at a specified OSNR
%   - Carrier frequency offset (CFO) between Tx laser and LO
%   - Laser phase noise (Lorentzian linewidth)
%   - Chromatic dispersion
%   - IQ amplitude and phase imbalance
%   - DC offset on each channel
%   - ADC quantization (8-bit)
%
% Output:
%   synthetic_adc_data.mat  containing:
%     ch1  - XI samples [Ns x 1 double]
%     ch2  - XQ samples [Ns x 1 double]
%     ch3  - YI samples [Ns x 1 double]
%     ch4  - YQ samples [Ns x 1 double]
%     metadata - struct with system parameters
%
% Usage:
%   generate_synthetic_ADC_data          % use default parameters
%   generate_synthetic_ADC_data(SNR_dB)  % override SNR
%
% -------------------------------------------------------------------------
% Authors: DSP Group
% -------------------------------------------------------------------------

function generate_synthetic_ADC_data(varargin)

robochameleon;   % initialise Robochameleon paths

%% =========================================================================
%  System parameters
% ==========================================================================
Rs        = 32e9;      % Symbol rate [Baud]
Fs        = 80e9;      % ADC sample rate [Sa/s]
Fc        = 193.1e12;  % Optical carrier [Hz]
Nss       = Fs / Rs;   % Samples per symbol = 2.5

N_sym     = 2^16;      % Symbols per polarization
M         = 16;        % QAM order
m         = log2(M);

% Impairments
SNR_dB    = 20;        % OSNR in 0.1nm ref. bandwidth (linear -> per-symbol)
if nargin >= 1,  SNR_dB = varargin{1}; end

CFO_Hz    = 150e6;     % Carrier frequency offset [Hz]
lw_Hz     = 100e3;     % Combined TX+LO linewidth [Hz]
CD_ps_nm  = 0;         % Chromatic dispersion [ps/nm] (0 = pre-compensated)
IQ_amp_imb = 0.05;     % Amplitude imbalance (fractional, 0 = none)
IQ_phase_imb = 3;      % Phase imbalance [degrees]
DC_offset  = 0.02;     % DC offset as fraction of signal RMS
ADC_bits   = 8;        % ADC resolution

fprintf('\n=== Synthetic ADC Data Generator ===\n');
fprintf('Rs = %.1f GBd,  Fs = %.1f GSa/s,  Nss = %.2f\n', ...
        Rs/1e9, Fs/1e9, Nss);
fprintf('SNR = %.1f dB,  CFO = %.0f MHz,  LW = %.0f kHz\n', ...
        SNR_dB, CFO_Hz/1e6, lw_Hz/1e3);

%% =========================================================================
%  Step 1: Generate random QAM16 symbols (Gray coded)
% ==========================================================================
fprintf('Generating QAM16 symbols...\n');
rng(42);   % reproducible

const      = constref('QAM', M);
const_norm = const / sqrt(mean(abs(const).^2));

n_bits_X  = N_sym * m;
n_bits_Y  = N_sym * m;
bits_X    = randi([0 1], n_bits_X, 1);
bits_Y    = randi([0 1], n_bits_Y, 1);

syms_X    = mapBitsToSymbols(bits_X, const_norm, m);
syms_Y    = mapBitsToSymbols(bits_Y, const_norm, m);

%% =========================================================================
%  Step 2: Pulse shape (Root-Raised Cosine, roll-off 0.1)
% ==========================================================================
fprintf('Pulse shaping (RRC, roll-off 0.1)...\n');
rolloff     = 0.1;
span_sym    = 32;        % filter span in symbols
rrc_len     = span_sym * round(Nss) + 1;
t_filt      = (-floor(rrc_len/2):floor(rrc_len/2)) / Nss;
rrc         = rrcFilter(t_filt, rolloff);
rrc         = rrc / norm(rrc);

% Upsample to Fs (Nss samples/symbol)
Nss_int     = round(Nss);   % integer approximation for upsampling
upsample_ratio = Nss_int;

XI_up       = zeros(N_sym * Nss_int, 1);
XQ_up       = zeros(N_sym * Nss_int, 1);
YI_up       = zeros(N_sym * Nss_int, 1);
YQ_up       = zeros(N_sym * Nss_int, 1);

XI_up(1:Nss_int:end) = real(syms_X);
XQ_up(1:Nss_int:end) = imag(syms_X);
YI_up(1:Nss_int:end) = real(syms_Y);
YQ_up(1:Nss_int:end) = imag(syms_Y);

XI_shaped   = conv(XI_up, rrc, 'same');
XQ_shaped   = conv(XQ_up, rrc, 'same');
YI_shaped   = conv(YI_up, rrc, 'same');
YQ_shaped   = conv(YQ_up, rrc, 'same');

Ns          = length(XI_shaped);

%% =========================================================================
%  Step 3: Add chromatic dispersion (if non-zero)
% ==========================================================================
if abs(CD_ps_nm) > 1e-3
    fprintf('Adding %.1f ps/nm chromatic dispersion...\n', CD_ps_nm);
    lambda  = 1550e-9;
    c       = 3e8;
    D_SI    = CD_ps_nm * 1e-12 / 1e-9 / 1e3;  % s/m^2 * m  but actually ps/(nm*km)
    % Convert: D [ps/nm/km] * L_km -> beta2 approx
    % H(f) = exp(j * pi * lambda^2 / c * D_ps_nm_km * L_km * f^2)
    % For total accumulated dispersion in ps/nm:
    D_acc   = CD_ps_nm * 1e-3;  % s/m (accumulated)
    Nfft    = 2^nextpow2(Ns);
    f       = (0:Nfft-1)' * (Fs/Nfft);
    f(f >= Fs/2) = f(f >= Fs/2) - Fs;
    omega   = 2*pi*f;
    phi_CD  = -D_acc * lambda^2 / (4*pi*c) * omega.^2;
    H_CD    = exp(1j * phi_CD);

    Ex_cd   = ifft(H_CD .* fft(XI_shaped + 1j*XQ_shaped, Nfft), Nfft);
    Ey_cd   = ifft(H_CD .* fft(YI_shaped + 1j*YQ_shaped, Nfft), Nfft);
    XI_shaped = real(Ex_cd(1:Ns));
    XQ_shaped = imag(Ex_cd(1:Ns));
    YI_shaped = real(Ey_cd(1:Ns));
    YQ_shaped = imag(Ey_cd(1:Ns));
end

%% =========================================================================
%  Step 4: Add phase noise (Wiener process)
% ==========================================================================
fprintf('Adding phase noise (LW = %.0f kHz)...\n', lw_Hz/1e3);
sigma_pn   = sqrt(2*pi * lw_Hz / Fs);   % per-sample phase noise std [rad]
phi_noise  = cumsum(sigma_pn * randn(Ns, 1));

% Apply shared phase noise (same LO for both polarizations)
Ex = (XI_shaped + 1j*XQ_shaped) .* exp(1j * phi_noise);
Ey = (YI_shaped + 1j*YQ_shaped) .* exp(1j * phi_noise);

%% =========================================================================
%  Step 5: Add frequency offset
% ==========================================================================
fprintf('Adding CFO = %.0f MHz...\n', CFO_Hz/1e6);
t_vec     = (0:Ns-1)' / Fs;
cfo_ramp  = exp(1j * 2*pi * CFO_Hz * t_vec);
Ex        = Ex .* cfo_ramp;
Ey        = Ey .* cfo_ramp;

%% =========================================================================
%  Step 6: Add AWGN
% ==========================================================================
fprintf('Adding AWGN at SNR = %.1f dB...\n', SNR_dB);
sig_pwr   = mean(abs(Ex).^2);
snr_lin   = 10^(SNR_dB/10);
% Per-sample noise power
% Note: SNR here is Es/N0 per polarization
noise_pwr = sig_pwr * Nss / snr_lin;  % noise power per complex sample
noise_std  = sqrt(noise_pwr / 2);

Ex = Ex + noise_std * (randn(Ns,1) + 1j*randn(Ns,1));
Ey = Ey + noise_std * (randn(Ns,1) + 1j*randn(Ns,1));

%% =========================================================================
%  Step 7: Add IQ imbalance
% ==========================================================================
fprintf('Adding IQ imbalance (%.1f%% amp, %.1f deg phase)...\n', ...
    IQ_amp_imb*100, IQ_phase_imb);
% Amplitude imbalance
XI_raw = real(Ex) * (1 + IQ_amp_imb);
XQ_raw = imag(Ex);
YI_raw = real(Ey) * (1 + IQ_amp_imb);
YQ_raw = imag(Ey);
% Phase imbalance: Q channel has extra phase error
dphi   = IQ_phase_imb * pi/180;
XQ_raw = XI_raw*sin(dphi) + XQ_raw*cos(dphi);
YQ_raw = YI_raw*sin(dphi) + YQ_raw*cos(dphi);

%% =========================================================================
%  Step 8: Add DC offset
% ==========================================================================
rms_sig = rms(XI_raw);
XI_raw  = XI_raw + DC_offset * rms_sig;
XQ_raw  = XQ_raw - DC_offset * rms_sig * 0.7;
YI_raw  = YI_raw + DC_offset * rms_sig * 1.2;
YQ_raw  = YQ_raw - DC_offset * rms_sig * 0.5;

%% =========================================================================
%  Step 9: ADC quantization
% ==========================================================================
fprintf('Quantizing to %d bits...\n', ADC_bits);
ch1 = quantize_adc(XI_raw, ADC_bits);
ch2 = quantize_adc(XQ_raw, ADC_bits);
ch3 = quantize_adc(YI_raw, ADC_bits);
ch4 = quantize_adc(YQ_raw, ADC_bits);

%% =========================================================================
%  Step 10: Save to file
% ==========================================================================
outfile = fullfile(fileparts(mfilename('fullpath')), 'synthetic_adc_data.mat');
metadata.Rs           = Rs;
metadata.Fs           = Fs;
metadata.Fc           = Fc;
metadata.M            = M;
metadata.N_sym        = N_sym;
metadata.SNR_dB       = SNR_dB;
metadata.CFO_Hz       = CFO_Hz;
metadata.lw_Hz        = lw_Hz;
metadata.CD_ps_nm     = CD_ps_nm;
metadata.IQ_amp_imb   = IQ_amp_imb;
metadata.IQ_phase_imb = IQ_phase_imb;
metadata.bits_X       = bits_X;
metadata.bits_Y       = bits_Y;
metadata.description  = 'Synthetic DP-QAM16 ADC data for DSP pipeline validation';

save(outfile, 'ch1', 'ch2', 'ch3', 'ch4', 'metadata', '-v7.3');
fprintf('Saved synthetic ADC data to:\n  %s\n', outfile);
fprintf('  %d samples per channel (%.2f ms)\n', Ns, Ns/Fs*1e3);

end

%% =========================================================================
%  Helper functions
% ==========================================================================

function syms = mapBitsToSymbols(bits, const, m)
    % Map bit vector to Gray-coded QAM symbols
    M    = length(const);
    nb   = length(bits);
    ns   = floor(nb/m);
    bits = bits(1:ns*m);
    mat  = reshape(bits, m, ns)';   % ns x m
    idx  = bi2de(mat, 'left-msb') + 1;
    idx  = mod(idx-1, M) + 1;
    syms = const(idx);
end

function h = rrcFilter(t, beta)
    % Root-raised cosine filter impulse response
    h = zeros(size(t));
    for i = 1:length(t)
        ti = t(i);
        if abs(ti) < 1e-10
            h(i) = 1 + beta*(4/pi - 1);
        elseif abs(abs(4*beta*ti) - 1) < 1e-10
            h(i) = (beta/sqrt(2)) * ...
                   ((1+2/pi)*sin(pi/(4*beta)) + (1-2/pi)*cos(pi/(4*beta)));
        else
            num  = sin(pi*ti*(1-beta)) + 4*beta*ti*cos(pi*ti*(1+beta));
            den  = pi*ti*(1-(4*beta*ti)^2);
            h(i) = num/den;
        end
    end
    h = h / norm(h);
end

function y = quantize_adc(x, nbits)
    % Saturating uniform quantizer centered at ±4*sigma
    levels = 2^nbits;
    clip   = 4 * std(x);
    x_clip = max(min(x, clip), -clip);
    % Map to integer levels
    x_norm = (x_clip + clip) / (2*clip);   % [0, 1]
    idx    = round(x_norm * (levels-1));
    % Map back to analog levels
    y      = double(idx) / (levels-1) * (2*clip) - clip;
end

% 1. Підготовка даних - алфавіт 26 літер (шаблон 7x5 = 35 біт)
chars = [
    '01110100011000111111100011000110001'; % A
    '11110100011000111110100011000111110'; % B
    '01110100011000010000100001000101110'; % C
    '11110100011000110001100011000111110'; % D
    '11111100001000011110100001000011111'; % E
    '11111100001000011110100001000010000'; % F
    '01110100011000010111100011000101110'; % G
    '10001100011000111111100011000110001'; % H
    '01110001000010000100001000010001110'; % I
    '00011000010000100001100011000101110'; % J
    '10001100101010011000101001001010001'; % K
    '10000100001000010000100001000011111'; % L
    '10001110111010110001100011000110001'; % M
    '10001110011010110011100011000110001'; % N
    '01110100011000110001100011000101110'; % O
    '11110100011000111110100001000010000'; % P
    '01110100011000110001101011001001101'; % Q
    '11110100011000111110101001001010001'; % R
    '01110100011000001110000011000101110'; % S
    '11111001000010000100001000010000100'; % T
    '10001100011000110001100011000101110'; % U
    '10001100011000110001010100010000100'; % V
    '10001100011000110101101011101110001'; % W
    '10001100010101000100010101000110001'; % X
    '10001100010101000100001000010000100'; % Y
    '11111000010001000100010001000011111'  % Z
];

alphabet = (chars' - '0');    % 35x26 - вектори-стовпці бінарних шаблонів
targets  = eye(26);           % 26x26 - one-hot цільові виходи
letter_names = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

% 2. Візуалізація прикладу літери (G = 7)
letter_index = 7;
plotchar_local(alphabet(:, letter_index), ...
    sprintf('Літера "%c" (alphabet(:,%d))', letter_names(letter_index), letter_index));

% 3. Формування архітектури мережі прямого поширення
% 35 входів, 26 виходів -> прихований шар: 31 нейрон
net_letters = feedforwardnet(31, 'trainlm');
net_letters.divideFcn       = '';     % Всі дані - на навчання
net_letters.trainParam.goal = 1e-6;   % Висока точність
% Примітка: epochs не обмежуємо - мережа зупиниться при досягненні goal

% 4. Навчання мережі
net_letters = train(net_letters, alphabet, targets);

%% 5. Аналіз стійкості до перешкод (пп. 6-7)
noise_levels      = 0 : 0.05 : 0.5;
mean_errors       = zeros(size(noise_levels));
trials_per_letter = 10;

fprintf('\n--- Результати тестування з шумом (feedforwardnet) ---\n');
fprintf('%-18s | %s\n', 'Рівень шуму (σ)', 'Середня евклідова помилка');
fprintf('%s\n', repmat('-', 1, 46));

for i = 1:length(noise_levels)
    sigma       = noise_levels(i);
    total_error = 0;
    
    for c = 1:26
        for k = 1:trials_per_letter
            % Гаусівський шум з обмеженням в інтервалі [-1, 1] (умова п. 6)
            noise_vec = sigma * randn(35, 1);
            noise_vec = max(min(noise_vec, 1), -1);   % clipping
            
            noisy_input = alphabet(:, c) + noise_vec;
            y_out       = net_letters(noisy_input);
            
            % Евклідова норма різниці з еталоном (умова п. 7)
            total_error = total_error + norm(targets(:, c) - y_out);
        end
    end
    
    mean_errors(i) = total_error / (26 * trials_per_letter);
    fprintf('σ = %.2f             | %.4f\n', sigma, mean_errors(i));
end

%% 6. Графік залежності помилки від рівня шуму
figure('Name', 'Залежність помилки від шуму (feedforwardnet)', 'NumberTitle', 'off');
plot(noise_levels, mean_errors, 'r-s', 'LineWidth', 2, 'MarkerFaceColor', 'r');
title('Залежність вихідної помилки від інтенсивності шуму (feedforwardnet)');
xlabel('Стандартне відхилення шуму (σ)');
ylabel('Середня сумарна помилка (Евклідова норма)');
grid on;

%% 7. Локальна функція відображення символу (замість plotchar з prprob)
function plotchar_local(vec, ttl)
    figure('Name', ttl, 'NumberTitle', 'off');
    ax = axes('Position', [0.1 0.1 0.8 0.8]);
    hold on; axis equal; axis off;
    rows = 7; cols = 5;
    mat = reshape(vec, cols, rows)';   % 7x5
    for r = 1:rows
        for c = 1:cols
            x0 = c - 1;
            y0 = rows - r;
            rectangle('Position', [x0, y0, 1, 1], 'EdgeColor', 'k', 'LineWidth', 1.2);
            if mat(r, c) == 1
                line([x0, x0+1], [y0, y0+1], 'Color', 'k', 'LineWidth', 1.2);
                line([x0, x0+1], [y0+1, y0], 'Color', 'k', 'LineWidth', 1.2);
            end
        end
    end
    xlim([-0.2, cols+0.2]); ylim([-0.2, rows+0.2]);
    title(ttl, 'FontSize', 13);
    hold off;
end
% 1. Підготовка навчальної вибірки (таблиця істинності XOR)
X = [0 1 0 1;
     0 0 1 1];
T = [0 1 1 0];

% 2. Визначення архітектури мережі
% Евристика: (2 входи + 1 вихід) / 2 = 1.5, але XOR потребує мінімум 2,
% на практиці 3 нейрони забезпечують стабільну збіжність.
hidden_neurons = 3;

net_xor = feedforwardnet(hidden_neurons, 'trainlm');
net_xor.divideFcn        = '';    % Всі дані — на навчання (даних дуже мало)
net_xor.trainParam.goal   = 1e-5;
net_xor.trainParam.epochs = 1000;

% 3. Тренування моделі
net_xor = train(net_xor, X, T);

%% 4. Тестування отриманої нейронної мережі
Y_pred    = net_xor(X);
Y_rounded = round(Y_pred);

fprintf('\n--- Тестування логічного елемента XOR ---\n');
fprintf('Вхід (X1, X2) | Очікувано | Вихід мережі | Округлено | OK?\n');
fprintf('-------------------------------------------------------------\n');
for i = 1:size(X, 2)
    ok = (Y_rounded(i) == T(i));
    fprintf('    (%d,  %d)    |     %d     |   %.5f    |     %d     | %s\n', ...
        X(1,i), X(2,i), T(i), Y_pred(i), Y_rounded(i), ...
        string(repmat('✓', 1, ok) + repmat('✗', 1, ~ok)));
end

% Перевірка загальної точності
accuracy = sum(Y_rounded == T) / numel(T) * 100;
fprintf('\nТочність мережі: %.1f%%\n', accuracy);
if accuracy == 100
    fprintf('Мережа успішно реалізує логічний елемент XOR.\n');
else
    fprintf('УВАГА: мережа не досягла 100%% точності. Спробуйте перетренувати.\n');
end

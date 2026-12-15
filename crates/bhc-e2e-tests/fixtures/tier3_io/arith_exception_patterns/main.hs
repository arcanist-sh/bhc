-- `ArithException`'s constructors as patterns on a caught exception.
import Control.Exception

describe :: Either ArithException Int -> String
describe r = case r of
  Left DivideByZero -> "divide by zero"
  Left Overflow -> "overflow"
  Left e -> "other " ++ show e
  Right v -> show v

main :: IO ()
main = do
  r1 <- try (evaluate (1 `div` (0 :: Int)))
  putStrLn (describe r1)
  r2 <- try (evaluate (7 `mod` (2 :: Int)))
  putStrLn (describe r2)
  handle (\e -> case e of
             DivideByZero -> putStrLn "handled"
             _ -> putStrLn "unexpected")
    (print (10 `quot` (0 :: Int)))

-- A guard that falls through to the next equation, using a where binding
-- of its own clause: the guard was tested outside the where (binary).
class Enc a where
  enc :: a -> String

instance Enc Integer where
  enc n | n >= lo && n <= hi = "small " ++ show n
   where
     lo = -100
     hi = 100
  enc n = "big " ++ sign
   where
     sign = if n < 0 then "-" else "+"

top :: Integer -> String
top n | n >= lo && n <= hi = "small"
 where
   lo = -100
   hi = 100
top n = "big " ++ sign
 where
   sign = if n < 0 then "-" else "+"

main :: IO ()
main = mapM_ putStrLn [enc (5 :: Integer), enc (500 :: Integer), enc (-500 :: Integer), top 5, top 500]

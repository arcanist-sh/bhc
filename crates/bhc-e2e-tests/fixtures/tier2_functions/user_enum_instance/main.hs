-- A hand-written Enum instance is used at its type: `succ` it leaves out
-- is `toEnum (fromEnum x + 1)`, and a range calls its `enumFromTo`.
data N = N Integer deriving Show

instance Enum N where
  toEnum i = N (toInteger i)
  fromEnum (N n) = fromInteger n
  enumFromTo (N a) (N b) = map N [a .. b]

data Level = Level Int deriving Show

instance Enum Level where
  toEnum = Level
  fromEnum (Level n) = n
  succ (Level n) = Level (min 3 (n + 1))
  pred (Level n) = Level (max 0 (n - 1))
  enumFromTo (Level a) (Level b) = map Level [a .. b]
  enumFromThenTo (Level a) (Level b) (Level c) = map Level [a, b .. c]

main :: IO ()
main = do
  print (succ (N 9), pred (N 9))
  print (fromEnum (N 41), toEnum 7 :: N)
  print [N 3 .. N 5]
  print (succ (Level 3), pred (Level 0), succ (Level 1))
  print [Level 1 .. Level 3]
  print [Level 0, Level 2 .. Level 7]

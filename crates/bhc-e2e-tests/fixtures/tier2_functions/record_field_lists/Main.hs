-- Several record fields sharing one signature, across lines (old-locale's
-- TimeLocale), and a doc comment at an instance body's indentation after
-- its last method (indexed-profunctors).
module Main where

data Locale = Locale {
        -- | names
        days :: [String],
        dateFmt, timeFmt,
        zoneFmt :: String
        } deriving (Show, Eq)

data P = P { px, py :: Int, label :: String } deriving Show

class Describe a where
  describe :: a -> String

instance Describe P where
  describe p = label p ++ "@" ++ show (px p, py p)

  -- | A doc comment at the body's indentation.
data Unit = Unit deriving Show

main :: IO ()
main = do
  let l = Locale ["Mon"] "%d" "%H" "%Z"
  print l
  print (timeFmt l, zoneFmt l)
  putStrLn (describe (P 1 2 "origin"))
  print (P { px = 3, py = 4, label = "q" }, Unit)

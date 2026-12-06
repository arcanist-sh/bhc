data Color = Red | Green | Blue deriving (Show, Eq, Enum, Bounded)
data Suit = Hearts | Spades | Clubs | Diamonds deriving (Show, Eq, Enum, Bounded)
data Shape = Circle Double | Rect { width :: Double, height :: Double } deriving Show

area :: Shape -> Double
area (Circle r) = 3 * r * r
area (Rect w h) = w * h

main :: IO ()
main = do
  print (toEnum 66 :: Char)
  print (toEnum 2 :: Color)
  print (toEnum 3 :: Suit)
  print (toEnum 7 :: Int)
  print (map toEnum [72, 105] :: String)
  print (map toEnum [0, 2] :: [Suit])
  print ([toEnum 1, toEnum 0] :: [Color])
  print (fromEnum Clubs + fromEnum Blue)
  print [minBound .. maxBound :: Suit]
  let s = Rect 2 3
  print (width s, height s, area s, area (Circle 1))

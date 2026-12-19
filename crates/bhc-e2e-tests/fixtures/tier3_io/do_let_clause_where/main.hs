module Main where
main :: IO ()
main = do
  let fixB (b1:b2:bs)
        | toClose b1 = b1 : sep : b2 : fixB bs
        where
          toClose 1 = False
          toClose _ = True
          sep = 0
      fixB (b:bs) = b : fixB bs
      fixB [] = []
  print (fixB [1, 2, 3, 4 :: Int])
  print (norm 1 [2, 1, 3, 1])
  where
    norm lev (2:bs) = lev : norm (lev + 1) cont ++ norm lev bs'
      where (cont, bs') = break (lt l) bs
            lt a b = b <= a
            l = 1 :: Int
    norm lev (b:bs) = b : norm lev bs
    norm _ [] = []

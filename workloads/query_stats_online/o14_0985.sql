SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=2 AND u.CreationDate<='2013-06-02 19:53:19'::timestamp;

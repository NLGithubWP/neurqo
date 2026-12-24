SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2010-09-08 14:38:22'::timestamp AND p.PostTypeId=2 AND u.Views>=480;

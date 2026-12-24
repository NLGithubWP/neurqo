SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND u.CreationDate<='2014-05-25 19:16:26'::timestamp AND u.UpVotes>=0;
